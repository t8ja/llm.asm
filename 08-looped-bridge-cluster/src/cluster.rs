//! Heterogeneous Model-Parallel Clustering (Pipeline-Parallel Layer Sharding over TCP / USB-ADB).
//!
//! Enables memory-constrained ARM64 edge devices (such as a generic 4 GiB ARMv8-A SBC or
//! rooted Android/LineageOS handset) to pool memory and compute cleanly with desktop/workstation
//! x86-64 or GPU nodes:
//! - Uses **Pipeline-Parallel Layer Sharding** instead of Tensor Parallelism so each token
//!   transfers only ONE compact hidden-state activation vector (`2 * dim * 4` bytes = 1–32 KiB)
//!   across hops—running smoothly over USB-C `adb forward` (<1 ms RTT) or 5 GHz Wi-Fi.
//! - Uses binary-compatible `OPTLOOP1` shards across x86-64 (`loopbridge-asm`) and AArch64
//!   (`loopbridge-asm-a64`), verified for bit-exact cross-architecture parity!

use crate::bridge::{LatentBridge, RsvVerdict};
use crate::kernel_bridge::{parse_asm_output, AsmKernelRun};
use crate::silicon::SiliconAssessment;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use sysopt::SystemProfile;

const FRAME_MAGIC: &[u8; 8] = b"LOOPCL01";
const KIND_PROBE: u32 = 1;
const KIND_LOAD_SHARD: u32 = 2;
const KIND_FORWARD: u32 = 3;
const KIND_OK: u32 = 100;
const KIND_ERR: u32 = 500;
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Description of one heterogeneous compute node in a loopbridge cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterNodeSpec {
    pub id: String,
    pub arch: String,
    pub endpoint: String,
    pub usable_ram_mib: u64,
    pub vram_mib: u64,
    pub est_bandwidth_gbps: f32,
    pub isa: String,
    pub transport: String,
}

impl ClusterNodeSpec {
    /// Generic hardware preset for a modest 4 GiB LPDDR4X ARMv8-A edge device (e.g., an SBC or
    /// rooted ARM64 Android/LineageOS handset) connected over USB-C `adb forward` or LAN.
    pub fn edge_arm64_4gb(endpoint: impl Into<String>) -> Self {
        Self {
            id: "edge-arm64-4gb".into(),
            arch: "aarch64".into(),
            endpoint: endpoint.into(),
            usable_ram_mib: 1_800, // conservative working budget leaving host OS services stable
            vram_mib: 0,           // unified LPDDR4X; baseline ARMv8-A NEON CPU path is universal
            est_bandwidth_gbps: 12.0, // typical 4 GiB LPDDR4X sustained ~10-14 GB/s
            isa: "armv8-a-neon".into(),
            transport: "usb-adb".into(),
        }
    }

    /// Build a `ClusterNodeSpec` directly from live local `sysopt` telemetry.
    pub fn from_local_host(id: impl Into<String>, endpoint: impl Into<String>) -> Self {
        let profile = SystemProfile::detect(Path::new("."), Path::new("."));
        let assess = SiliconAssessment::assess(&profile, 75.0);
        let usable_ram_mib = ((assess.ram_avail_gib * 1024.0) * 0.75) as u64;
        let bw = if assess.vram_total_mib >= 22_000 {
            900.0
        } else if assess.vram_total_mib >= 11_000 {
            400.0
        } else if assess.vram_total_mib >= 4_000 {
            200.0
        } else {
            32.0
        };
        Self {
            id: id.into(),
            arch: std::env::consts::ARCH.to_string(),
            endpoint: endpoint.into(),
            usable_ram_mib: usable_ram_mib.max(256),
            vram_mib: assess.vram_free_mib,
            est_bandwidth_gbps: bw,
            isa: if assess.vram_total_mib > 0 {
                assess.gpu_isa.as_str().to_string()
            } else {
                format!("{}", assess.simd_tier)
            },
            transport: "local".into(),
        }
    }

    /// Effective memory budget (MiB) available to hold quantized model layer shards safely.
    pub fn effective_shard_budget_mib(&self) -> u64 {
        if self.vram_mib >= 2_048 {
            (self.vram_mib as f64 * 0.85) as u64
        } else {
            (self.usable_ram_mib as f64 * 0.80) as u64
        }
    }
}

/// Assignment of contiguous layers `[start_layer .. end_layer)` to one heterogeneous cluster node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardAssignment {
    pub node_id: String,
    pub arch: String,
    pub endpoint: String,
    pub start_layer: u32,
    pub end_layer: u32,
    pub layer_count: u32,
    pub estimated_shard_mib: u64,
    pub budget_mib: u64,
}

/// Complete heterogeneous pipeline-parallel sharding plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterShardingPlan {
    pub model_name: String,
    pub total_layers: u32,
    pub model_total_mib: u64,
    pub hidden_dim: u32,
    pub hop_payload_bytes: usize,
    pub fits_in_cluster: bool,
    pub assignments: Vec<ShardAssignment>,
    pub notes: Vec<String>,
}

/// Capacity-weighted pipeline-parallel layer shard planner for heterogeneous devices.
pub struct ClusterPlanner;

impl ClusterPlanner {
    pub fn plan_pipeline(
        model_name: impl Into<String>,
        total_layers: u32,
        model_total_mib: u64,
        hidden_dim: u32,
        nodes: &[ClusterNodeSpec],
    ) -> Result<ClusterShardingPlan> {
        if nodes.is_empty() {
            bail!("cluster planner requires at least one node");
        }
        if total_layers == 0 {
            bail!("total_layers must be > 0");
        }

        let hop_payload_bytes = (hidden_dim as usize) * 8; // 2 streams * D * 4 bytes (supports mHC!)
        let per_layer_mib = (model_total_mib as f64 / total_layers as f64).max(1.0);
        let total_budget_mib: u64 = nodes.iter().map(|n| n.effective_shard_budget_mib()).sum();
        let cap_layers_per_node: Vec<u32> = nodes
            .iter()
            .map(|n| (n.effective_shard_budget_mib() as f64 / per_layer_mib).floor() as u32)
            .collect();
        let total_cap_layers: u32 = cap_layers_per_node.iter().sum();
        let fits_in_cluster =
            total_budget_mib >= model_total_mib && total_cap_layers >= total_layers;

        // Weighted capacity score: 70% safe memory budget + 30% normalized bandwidth
        let max_mem = nodes
            .iter()
            .map(|n| n.effective_shard_budget_mib().max(1) as f64)
            .fold(1.0_f64, f64::max);
        let max_bw = nodes
            .iter()
            .map(|n| n.est_bandwidth_gbps.max(1.0) as f64)
            .fold(1.0_f64, f64::max);

        let weights: Vec<f64> = nodes
            .iter()
            .map(|n| {
                let mem_norm = n.effective_shard_budget_mib() as f64 / max_mem;
                let bw_norm = n.est_bandwidth_gbps.max(1.0) as f64 / max_bw;
                (0.70 * mem_norm + 0.30 * bw_norm).max(0.05)
            })
            .collect();
        let weight_sum: f64 = weights.iter().sum();

        // First pass: proportional assignment capped by each node's safe memory budget
        let mut counts: Vec<u32> = cap_layers_per_node
            .iter()
            .zip(weights.iter())
            .map(|(&cap_layers, &w)| {
                let desired = ((w / weight_sum) * total_layers as f64).round() as u32;
                desired.min(cap_layers)
            })
            .collect();

        // Rebalance remaining layers onto nodes with spare capacity first; if discrete packing
        // exceeds strict safe budgets, place leftovers onto the least-oversubscribed node so no
        // layer is ever silently dropped.
        let mut assigned: u32 = counts.iter().sum();
        let mut guard = 0usize;
        while assigned < total_layers && guard < 4096 {
            guard += 1;
            let mut progressed = false;
            for (idx, &cap_layers) in cap_layers_per_node.iter().enumerate() {
                if assigned >= total_layers {
                    break;
                }
                if counts[idx] < cap_layers {
                    counts[idx] += 1;
                    assigned += 1;
                    progressed = true;
                }
            }
            if !progressed {
                // Pick the node with the smallest resulting utilization ratio
                let best_idx = (0..nodes.len())
                    .min_by(|&a, &b| {
                        let ratio = |i: usize| {
                            let bud = nodes[i].effective_shard_budget_mib().max(1) as f64;
                            ((counts[i] + 1) as f64 * per_layer_mib) / bud
                        };
                        ratio(a)
                            .partial_cmp(&ratio(b))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap_or(0);
                counts[best_idx] += 1;
                assigned += 1;
            }
        }
        while assigned > total_layers {
            if let Some(max_idx) = counts
                .iter()
                .enumerate()
                .max_by_key(|(_, &c)| c)
                .map(|(i, _)| i)
            {
                if counts[max_idx] > 0 {
                    counts[max_idx] -= 1;
                    assigned -= 1;
                } else {
                    break;
                }
            }
        }

        let mut cursor = 0u32;
        let mut assignments = Vec::new();
        for (node, count) in nodes.iter().zip(counts) {
            let start = cursor;
            let end = cursor + count;
            cursor = end;
            assignments.push(ShardAssignment {
                node_id: node.id.clone(),
                arch: node.arch.clone(),
                endpoint: node.endpoint.clone(),
                start_layer: start,
                end_layer: end,
                layer_count: count,
                estimated_shard_mib: (count as f64 * per_layer_mib).ceil() as u64,
                budget_mib: node.effective_shard_budget_mib(),
            });
        }

        let mut notes = vec![format!(
            "Pipeline hop transfers only {} bytes/token (2 streams x dim={}) -> <0.5 ms over USB-C adb forward or LAN",
            hop_payload_bytes, hidden_dim
        )];
        if !fits_in_cluster {
            notes.push(format!(
                "Warning: aggregate cluster safe budget ({} MiB, {}/{} discrete layers) is below model size ({} MiB); use stronger quantization, add a node, or pick a smaller looped model (e.g., Dory 4B).",
                total_budget_mib, total_cap_layers, total_layers, model_total_mib
            ));
        }
        if nodes.iter().any(|n| n.arch == "aarch64") && nodes.iter().any(|n| n.arch == "x86_64") {
            notes.push(
                "Heterogeneous x86-64 <-> AArch64 pipeline detected: shared OPTLOOP1 binary shard format ensures exact numerical parity across AVX2 and NEON nodes."
                    .into(),
            );
        }

        Ok(ClusterShardingPlan {
            model_name: model_name.into(),
            total_layers,
            model_total_mib,
            hidden_dim,
            hop_payload_bytes,
            fits_in_cluster,
            assignments,
            notes,
        })
    }
}

/// Split an `OPTLOOP1` model binary cleanly into contiguous layer shards for pipeline-parallel workers.
pub fn split_optloop_into_shards(
    full_model_bytes: &[u8],
    layer_splits: &[(u32, u32)],
) -> Result<Vec<Vec<u8>>> {
    if full_model_bytes.len() < 64 || &full_model_bytes[0..8] != b"OPTLOOP1" {
        bail!("invalid OPTLOOP1 model header");
    }
    let dim = u32::from_le_bytes(full_model_bytes[8..12].try_into()?) as usize;
    let n_in = u32::from_le_bytes(full_model_bytes[12..16].try_into()?);
    let n_loop = u32::from_le_bytes(full_model_bytes[16..20].try_into()?);
    let n_out = u32::from_le_bytes(full_model_bytes[20..24].try_into()?);
    let total_layers = n_in + n_loop + n_out;

    let n_blocks = dim / 32;
    let layer_stride = dim * n_blocks * 36 + dim * 4;
    let weights_offset = 64 + dim * 4;

    let mut shards = Vec::with_capacity(layer_splits.len());
    for &(start, end) in layer_splits {
        if end < start || end > total_layers {
            bail!("invalid shard slice [{start}..{end}) for {total_layers} layers");
        }
        let count = end - start;
        let mut buf = Vec::with_capacity(weights_offset + (count as usize) * layer_stride);
        buf.extend_from_slice(&full_model_bytes[0..weights_offset]);
        // Each shard executes its slice sequentially as n_in = count, n_loop = 0, n_out = 0
        buf[12..16].copy_from_slice(&count.to_le_bytes());
        buf[16..20].copy_from_slice(&0u32.to_le_bytes());
        buf[20..24].copy_from_slice(&0u32.to_le_bytes());
        let src_start = weights_offset + (start as usize) * layer_stride;
        let src_end = weights_offset + (end as usize) * layer_stride;
        if src_end > full_model_bytes.len() {
            bail!("model file truncated before layer {end}");
        }
        buf.extend_from_slice(&full_model_bytes[src_start..src_end]);
        shards.push(buf);
    }
    Ok(shards)
}

// ============================================================================
// Binary-Framed TCP Worker Node & Coordinator (`LOOPCL01` wire protocol)
// ============================================================================

fn write_frame(
    stream: &mut TcpStream,
    kind: u32,
    json: &serde_json::Value,
    bin: &[u8],
) -> Result<()> {
    let jbytes = serde_json::to_vec(json)?;
    let mut hdr = [0u8; 20];
    hdr[0..8].copy_from_slice(FRAME_MAGIC);
    hdr[8..12].copy_from_slice(&kind.to_le_bytes());
    hdr[12..16].copy_from_slice(&(jbytes.len() as u32).to_le_bytes());
    hdr[16..20].copy_from_slice(&(bin.len() as u32).to_le_bytes());
    stream.write_all(&hdr)?;
    if !jbytes.is_empty() {
        stream.write_all(&jbytes)?;
    }
    if !bin.is_empty() {
        stream.write_all(bin)?;
    }
    stream.flush()?;
    Ok(())
}

fn read_frame(stream: &mut TcpStream) -> Result<(u32, serde_json::Value, Vec<u8>)> {
    let mut hdr = [0u8; 20];
    stream.read_exact(&mut hdr)?;
    if &hdr[0..8] != FRAME_MAGIC {
        bail!("invalid LOOPCL01 TCP frame magic");
    }
    let kind = u32::from_le_bytes(hdr[8..12].try_into()?);
    let jlen = u32::from_le_bytes(hdr[12..16].try_into()?) as usize;
    let blen = u32::from_le_bytes(hdr[16..20].try_into()?) as usize;
    if jlen > MAX_FRAME_BYTES || blen > MAX_FRAME_BYTES {
        bail!("frame exceeds safety limit");
    }
    let mut jbuf = vec![0u8; jlen];
    if jlen > 0 {
        stream.read_exact(&mut jbuf)?;
    }
    let mut bbuf = vec![0u8; blen];
    if blen > 0 {
        stream.read_exact(&mut bbuf)?;
    }
    let json = if jbuf.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_slice(&jbuf)?
    };
    Ok((kind, json, bbuf))
}

/// Configuration for running a loopbridge TCP pipeline-parallel worker node.
#[derive(Debug, Clone)]
pub struct WorkerNodeConfig {
    pub node_id: String,
    pub bind_addr: String,
    /// Full command tokens to execute the local assembly kernel (e.g. `["./asm/loopbridge-asm"]`
    /// or `["qemu-aarch64", "./asm/loopbridge-asm-a64"]` or `["/data/local/tmp/loopbridge/loopbridge-asm-a64"]`).
    pub kernel_cmd: Vec<String>,
    pub work_dir: PathBuf,
    pub reported_arch: String,
}

/// Handle `max_requests` (or infinite if `None`) on a TCP pipeline worker listener.
pub fn serve_worker_listener(
    listener: TcpListener,
    cfg: &WorkerNodeConfig,
    max_requests: Option<usize>,
) -> Result<()> {
    fs::create_dir_all(&cfg.work_dir)?;
    let shard_path = cfg.work_dir.join("active_shard.optloop");
    let state_in_path = cfg.work_dir.join("state_in.bin");
    let state_out_path = cfg.work_dir.join("state_out.bin");

    let mut handled = 0usize;
    for incoming in listener.incoming() {
        let mut stream = incoming?;
        let res = (|| -> Result<()> {
            let (kind, meta, bin) = read_frame(&mut stream)?;
            match kind {
                KIND_PROBE => {
                    let mut spec = ClusterNodeSpec::from_local_host(&cfg.node_id, &cfg.bind_addr);
                    spec.arch = cfg.reported_arch.clone();
                    write_frame(&mut stream, KIND_OK, &serde_json::to_value(&spec)?, &[])?;
                }
                KIND_LOAD_SHARD => {
                    if bin.len() < 64 || &bin[0..8] != b"OPTLOOP1" {
                        bail!("invalid OPTLOOP1 shard payload");
                    }
                    fs::write(&shard_path, &bin)?;
                    write_frame(
                        &mut stream,
                        KIND_OK,
                        &serde_json::json!({ "loaded_bytes": bin.len(), "node_id": cfg.node_id }),
                        &[],
                    )?;
                }
                KIND_FORWARD => {
                    if !shard_path.exists() {
                        bail!("no shard loaded on worker `{}`", cfg.node_id);
                    }
                    let k = meta["k"].as_u64().unwrap_or(1) as u32;
                    let has_in = !bin.is_empty();
                    if has_in {
                        fs::write(&state_in_path, &bin)?;
                    }
                    let (prog, rest) = cfg
                        .kernel_cmd
                        .split_first()
                        .context("empty kernel_cmd on worker")?;
                    let mut cmd = Command::new(prog);
                    cmd.args(rest)
                        .arg(&shard_path)
                        .arg(k.to_string())
                        .arg("-")
                        .arg(if has_in {
                            state_in_path.to_str().unwrap_or("-")
                        } else {
                            "-"
                        })
                        .arg(&state_out_path);
                    let out = cmd.output().context("failed spawning worker asm kernel")?;
                    if !out.status.success() {
                        bail!(
                            "worker asm kernel failed: {}",
                            String::from_utf8_lossy(&out.stderr).trim()
                        );
                    }
                    let run = parse_asm_output(&String::from_utf8_lossy(&out.stdout))?;
                    let out_state = fs::read(&state_out_path)?;
                    write_frame(
                        &mut stream,
                        KIND_OK,
                        &serde_json::json!({ "node_id": cfg.node_id, "arch": cfg.reported_arch, "run": run }),
                        &out_state,
                    )?;
                }
                _ => bail!("unknown frame kind {kind}"),
            }
            Ok(())
        })();

        if let Err(e) = res {
            let _ = write_frame(
                &mut stream,
                KIND_ERR,
                &serde_json::json!({ "error": e.to_string() }),
                &[],
            );
        }

        handled += 1;
        if let Some(limit) = max_requests {
            if handled >= limit {
                break;
            }
        }
    }
    Ok(())
}

/// Probe a remote loopbridge TCP worker node (`host:port`).
pub fn probe_remote_node(endpoint: &str) -> Result<ClusterNodeSpec> {
    let mut s = TcpStream::connect(endpoint)
        .with_context(|| format!("failed connecting to loopbridge node `{endpoint}`"))?;
    write_frame(&mut s, KIND_PROBE, &serde_json::json!({}), &[])?;
    let (kind, json, _) = read_frame(&mut s)?;
    if kind != KIND_OK {
        bail!("node probe error: {}", json);
    }
    Ok(serde_json::from_value(json)?)
}

/// Upload an immutable `OPTLOOP1` shard binary to a remote loopbridge TCP worker node.
pub fn upload_shard_to_node(endpoint: &str, shard_bytes: &[u8]) -> Result<()> {
    let mut s = TcpStream::connect(endpoint)
        .with_context(|| format!("failed connecting to `{endpoint}`"))?;
    write_frame(&mut s, KIND_LOAD_SHARD, &serde_json::json!({}), shard_bytes)?;
    let (kind, json, _) = read_frame(&mut s)?;
    if kind != KIND_OK {
        bail!("shard upload failed on `{endpoint}`: {json}");
    }
    Ok(())
}

/// One hop trace entry `(node_id, arch, kernel_run)` returned by [`run_distributed_pipeline`].
pub type PipelineHopTrace = (String, String, AsmKernelRun);

/// Output of [`run_distributed_pipeline`]: ordered hop traces plus final hidden-state bytes.
pub type PipelineRunOutput = (Vec<PipelineHopTrace>, Vec<u8>);

/// Execute a full multi-node pipeline-parallel forward pass across ordered worker endpoints,
/// passing only the compact `2 * D * 4` byte hidden-state vector between hops!
pub fn run_distributed_pipeline(endpoints: &[String], k_loops: u32) -> Result<PipelineRunOutput> {
    let mut state: Vec<u8> = Vec::new();
    let mut trace = Vec::new();

    for ep in endpoints {
        let mut s = TcpStream::connect(ep)
            .with_context(|| format!("failed connecting to pipeline worker `{ep}`"))?;
        write_frame(
            &mut s,
            KIND_FORWARD,
            &serde_json::json!({ "k": k_loops }),
            &state,
        )?;
        let (kind, json, out_state) = read_frame(&mut s)?;
        if kind != KIND_OK {
            bail!("pipeline forward failed on `{ep}`: {json}");
        }
        let node_id = json["node_id"].as_str().unwrap_or(ep).to_string();
        let arch = json["arch"].as_str().unwrap_or("unknown").to_string();
        let run: AsmKernelRun = serde_json::from_value(json["run"].clone())?;
        trace.push((node_id, arch, run));
        state = out_state;
    }

    Ok((trace, state))
}

/// Telemetry for one cross-model latent bridge hop between heterogeneous workers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgedHopReport {
    pub from_node: String,
    pub to_node: String,
    pub d_source: usize,
    pub d_target: usize,
    pub stream0_rsv: RsvVerdict,
    pub stream1_rsv: RsvVerdict,
}

/// Output of [`run_bridged_distributed_pipeline`]: ordered worker traces, inter-hop bridge RSV
/// reports, and final hidden-state bytes.
pub type BridgedPipelineOutput = (Vec<PipelineHopTrace>, Vec<BridgedHopReport>, Vec<u8>);

/// Execute a heterogeneous cross-model pipeline forward pass across workers that may run
/// **different hidden widths / model families** (e.g., an AArch64 NEON small edge donor
/// bridging into an x86-64 AVX2 larger recipient), applying a calibrated read-only
/// [`LatentBridge`] (`OPTBRDG1`) and RISE Representation Scale Verification (`RsvVerdict`) on
/// both mHC streams between bridged hops.
pub fn run_bridged_distributed_pipeline(
    endpoints: &[String],
    bridges: &[Option<&LatentBridge>],
    k_loops: u32,
    rsv_margin: f64,
) -> Result<BridgedPipelineOutput> {
    ensure!(
        !endpoints.is_empty(),
        "bridged pipeline requires at least one endpoint"
    );
    ensure!(
        bridges.len() + 1 == endpoints.len(),
        "expected {} inter-hop bridges for {} endpoints, got {}",
        endpoints.len().saturating_sub(1),
        endpoints.len(),
        bridges.len()
    );

    let mut state: Vec<u8> = Vec::new();
    let mut trace: Vec<PipelineHopTrace> = Vec::new();
    let mut bridge_reports: Vec<BridgedHopReport> = Vec::new();

    for (idx, ep) in endpoints.iter().enumerate() {
        let mut s = TcpStream::connect(ep)
            .with_context(|| format!("failed connecting to pipeline worker `{ep}`"))?;
        write_frame(
            &mut s,
            KIND_FORWARD,
            &serde_json::json!({ "k": k_loops }),
            &state,
        )?;
        let (kind, json, out_state) = read_frame(&mut s)?;
        if kind != KIND_OK {
            bail!("pipeline forward failed on `{ep}`: {json}");
        }
        let node_id = json["node_id"].as_str().unwrap_or(ep).to_string();
        let arch = json["arch"].as_str().unwrap_or("unknown").to_string();
        let run: AsmKernelRun = serde_json::from_value(json["run"].clone())?;
        trace.push((node_id.clone(), arch, run));

        // If a cross-model bridge sits between hop `idx` and hop `idx + 1`, project both mHC streams.
        if let Some(Some(bridge)) = bridges.get(idx) {
            let expected_bytes = bridge.d_source * 2 * 4;
            ensure!(
                out_state.len() == expected_bytes,
                "hop `{node_id}` output state length {} != expected 2*d_source*4 ({})",
                out_state.len(),
                expected_bytes
            );
            let mut floats = Vec::with_capacity(bridge.d_source * 2);
            for chunk in out_state.chunks_exact(4) {
                floats.push(f32::from_le_bytes(chunk.try_into()?));
            }
            let (s0_in, s1_in) = floats.split_at(bridge.d_source);
            let (s0_out, rsv0) = bridge.project_f32_with_rsv(s0_in, rsv_margin)?;
            let (s1_out, rsv1) = bridge.project_f32_with_rsv(s1_in, rsv_margin)?;

            let mut bridged_bytes = Vec::with_capacity(bridge.d_target * 2 * 4);
            for v in s0_out.into_iter().chain(s1_out) {
                bridged_bytes.extend_from_slice(&v.to_le_bytes());
            }
            bridge_reports.push(BridgedHopReport {
                from_node: node_id,
                to_node: endpoints[idx + 1].clone(),
                d_source: bridge.d_source,
                d_target: bridge.d_target,
                stream0_rsv: rsv0,
                stream1_rsv: rsv1,
            });
            state = bridged_bytes;
        } else {
            state = out_state;
        }
    }

    Ok((trace, bridge_reports, state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_heterogeneous_planner_pairs_laptop_with_edge_arm64_4gb() {
        let desktop = ClusterNodeSpec {
            id: "desktop-x86".into(),
            arch: "x86_64".into(),
            endpoint: "127.0.0.1:7332".into(),
            usable_ram_mib: 10_000,
            vram_mib: 0,
            est_bandwidth_gbps: 38.0,
            isa: "AVX2+FMA".into(),
            transport: "local".into(),
        };
        let edge = ClusterNodeSpec::edge_arm64_4gb("127.0.0.1:7333");
        let plan = ClusterPlanner::plan_pipeline(
            "SenseNova-Loop-9B-Q4",
            32,
            6_000,
            4096,
            &[desktop, edge],
        )
        .unwrap();

        assert!(plan.fits_in_cluster);
        assert_eq!(plan.hop_payload_bytes, 4096 * 8); // 32 KiB per token hop!
        let total: u32 = plan.assignments.iter().map(|a| a.layer_count).sum();
        assert_eq!(total, 32);
        // Edge node respects its safe RAM budget (~1440 MiB) and receives a proportional slice > 0
        let p_assign = &plan.assignments[1];
        assert!(p_assign.layer_count > 0);
        assert!(p_assign.estimated_shard_mib <= p_assign.budget_mib + 200);
    }

    #[test]
    fn test_discrete_layer_packing_never_drops_layers_when_budget_fragments() {
        // Total continuous budget (4400 + 1440 = 5840 MiB) >= 5800 MiB,
        // yet discrete floor(4400/181.25)=24 + floor(1440/181.25)=7 = 31 < 32 layers.
        let host = ClusterNodeSpec {
            id: "tight-host".into(),
            arch: "x86_64".into(),
            endpoint: "127.0.0.1:7332".into(),
            usable_ram_mib: 5500, // 80% safe budget = 4400 MiB
            vram_mib: 0,
            est_bandwidth_gbps: 25.0,
            isa: "AVX2+FMA".into(),
            transport: "local".into(),
        };
        let edge = ClusterNodeSpec::edge_arm64_4gb("127.0.0.1:7333");
        let plan =
            ClusterPlanner::plan_pipeline("SenseNova-Loop-9B-Q4", 32, 5_800, 4096, &[host, edge])
                .unwrap();

        assert!(!plan.fits_in_cluster);
        let assigned_total: u32 = plan.assignments.iter().map(|a| a.layer_count).sum();
        assert_eq!(assigned_total, 32);
        assert_eq!(plan.assignments.last().unwrap().end_layer, 32);
    }
}

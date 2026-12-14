//! Native Antigravity (`agy`) Model Context Protocol (MCP) JSON-RPC 2.0 Server.
//!
//! Allows Antigravity CLI (`agy`), Antigravity desktop, Hermes Agent, or any MCP client
//! to directly inspect host silicon, plan heterogeneous clusters (including generic 4 GiB
//! ARM64 edge devices), probe live TCP shard nodes, benchmark the zero-libc x86-64/AArch64
//! assembly kernels, run the Restart-Test gate, and boot-verify the bare-metal Ring-0 OS in QEMU.
//!
//! Register with Antigravity CLI:
//!   `agy mcp add loopbridge -- /path/to/loopbridge mcp`
//! Or run `loopbridge agy-register --apply`.

use crate::cluster::{probe_remote_node, ClusterNodeSpec, ClusterPlanner};
use crate::inhabit::{
    DeltaPatchDescriptor, InhabitationPlan, PairedEvalOutcome, RestartTestGate, WeightEditKind,
};
use crate::kernel_bridge::{ensure_asm_kernel_built, run_asm_kernel, write_synthetic_optloop};
use crate::silicon::SiliconAssessment;
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use sysopt::SystemProfile;

const PROTOCOL_VERSION: &str = "2024-11-05";

/// Serve MCP JSON-RPC 2.0 over stdin/stdout line-delimited frames.
pub fn run_mcp_stdio(repo_root: &Path) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                writeln!(stdout, "{err}")?;
                stdout.flush()?;
                continue;
            }
        };

        if let Some(resp) = handle_mcp_request(&req, repo_root) {
            writeln!(stdout, "{resp}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

/// Pure request dispatcher (directly unit-testable without stdio pipes).
pub fn handle_mcp_request(req: &Value, repo_root: &Path) -> Option<Value> {
    let method = req["method"].as_str().unwrap_or("");
    let id = req.get("id").cloned();

    // JSON-RPC notifications have no `id` and expect no reply
    if method.starts_with("notifications/") || id.is_none() {
        return None;
    }
    let id = id.unwrap();

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "loopbridge",
                "version": env!("CARGO_PKG_VERSION")
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": mcp_tool_catalog() })),
        "tools/call" => {
            let name = req["params"]["name"].as_str().unwrap_or("");
            let args = &req["params"]["arguments"];
            match dispatch_tool(name, args, repo_root) {
                Ok(val) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                    }],
                    "isError": false
                })),
                Err(e) => Ok(json!({
                    "content": [{
                        "type": "text",
                        "text": format!("error: {e}")
                    }],
                    "isError": true
                })),
            }
        }
        _ => Err(anyhow::anyhow!("method not found: {method}")),
    };

    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err(e) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": e.to_string() }
        }),
    })
}

fn mcp_tool_catalog() -> Value {
    json!([
        {
            "name": "loopbridge_silicon_probe",
            "description": "Probe live host CPU SIMD, GPU compute ISA (SM86/SM89/SM120/AMD/Intel), VRAM contention, zero-libc ASM eligibility, and Looped K-depth schedule via sysopt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_gpu_busy": { "type": "number", "default": 75.0 }
                }
            }
        },
        {
            "name": "loopbridge_plan",
            "description": "Synthesize the 5-layer hardware-to-runtime stack plan for the current machine.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "loopbridge_cluster_plan",
            "description": "Compute a heterogeneous pipeline-parallel layer sharding plan across local host + optional generic 4 GiB ARM64 edge preset or custom ARM64/x86-64 nodes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_name": { "type": "string", "default": "SenseNova-Loop-9B-Q4" },
                    "total_layers": { "type": "integer", "default": 32 },
                    "model_total_mib": { "type": "integer", "default": 5800 },
                    "hidden_dim": { "type": "integer", "default": 4096 },
                    "include_edge_arm64": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "loopbridge_cluster_probe_node",
            "description": "Probe a live remote loopbridge TCP shard worker (e.g. ARM64 edge worker at 127.0.0.1:7332 via adb forward).",
            "inputSchema": {
                "type": "object",
                "required": ["endpoint"],
                "properties": {
                    "endpoint": { "type": "string" }
                }
            }
        },
        {
            "name": "loopbridge_bench_asm",
            "description": "Build and execute the ~8.8 KB zero-libc x86-64 AVX2 looped + Restart-Test assembly kernel live across K=1/2/4.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dim": { "type": "integer", "default": 128 }
                }
            }
        },
        {
            "name": "loopbridge_restart_gate",
            "description": "Evaluate a candidate self-rewriting .optpatch delta using Fan et al. (arXiv:2611.21885) >=27B scale floor and paired-seed zero-regression rules.",
            "inputSchema": {
                "type": "object",
                "required": ["model_params_billions", "paired_tasks", "base_score_pct", "candidate_score_pct", "regressions"],
                "properties": {
                    "model_params_billions": { "type": "number" },
                    "paired_tasks": { "type": "integer" },
                    "base_score_pct": { "type": "number" },
                    "candidate_score_pct": { "type": "number" },
                    "regressions": { "type": "integer" },
                    "nan_or_inf_detected": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "loopbridge_baremetal_selftest",
            "description": "Boot the 14 KB zero-Linux x86-64 Ring-0 bare-metal OS (os/loopbridge-os.elf) inside QEMU and return the COM1 hardware probe & selftest verdict.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        },
        {
            "name": "loopbridge_bridge_calibrate_demo",
            "description": "Calibrate and benchmark closed-form cross-model latent bridges (Plato's Key variance-matched semi-orthogonal Procrustes, Plato's Imprint Spectrally Whitened Procrustes with Position-0 sink detection, Rescaled Ridge, Platonic Hub A->Hub->B chaining, and RISE Representation Scale Verification).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "d_source": { "type": "integer", "default": 16 },
                    "d_target": { "type": "integer", "default": 32 },
                    "simulate_sink_collapse": { "type": "boolean", "default": false },
                    "test_hub_chain": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "loopbridge_bridge_check_architecture",
            "description": "Check verified Dec 2026 model architectures (Qwen4-35B-A3B, Inkling-2-Mini, Gemma-4-E2B/31B, Qwen3.8-27B, Qwen3.5-4B, Ministral-3-3B) for MoE routers, discrete-token PLE tables, continuous latent-loop readiness, and Plato's Key bridging guidance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Optional substring filter (e.g. 'qwen4', 'inkling', 'gemma', 'dense')." }
                }
            }
        }
    ])
}

fn dispatch_tool(name: &str, args: &Value, repo_root: &Path) -> Result<Value> {
    match name {
        "loopbridge_silicon_probe" => {
            let max_busy = args["max_gpu_busy"].as_f64().unwrap_or(75.0) as f32;
            let profile = SystemProfile::detect(Path::new("."), Path::new("."));
            Ok(serde_json::to_value(SiliconAssessment::assess(
                &profile, max_busy,
            ))?)
        }
        "loopbridge_plan" => {
            let profile = SystemProfile::detect(Path::new("."), Path::new("."));
            let assess = SiliconAssessment::assess(&profile, 75.0);
            Ok(serde_json::to_value(InhabitationPlan::build(assess, None))?)
        }
        "loopbridge_cluster_plan" => {
            let model_name = args["model_name"]
                .as_str()
                .unwrap_or("SenseNova-Loop-9B-Q4");
            let total_layers = args["total_layers"].as_u64().unwrap_or(32) as u32;
            let model_total_mib = args["model_total_mib"].as_u64().unwrap_or(5_800);
            let hidden_dim = args["hidden_dim"].as_u64().unwrap_or(4096) as u32;
            let include_edge_arm64 = args["include_edge_arm64"].as_bool().unwrap_or(true);

            let mut nodes = vec![ClusterNodeSpec::from_local_host(
                "local-host",
                "127.0.0.1:7332",
            )];
            if include_edge_arm64 {
                nodes.push(ClusterNodeSpec::edge_arm64_4gb("127.0.0.1:7333"));
            }
            let plan = ClusterPlanner::plan_pipeline(
                model_name,
                total_layers,
                model_total_mib,
                hidden_dim,
                &nodes,
            )?;
            Ok(serde_json::to_value(plan)?)
        }
        "loopbridge_cluster_probe_node" => {
            let ep = args["endpoint"]
                .as_str()
                .context("missing required `endpoint`")?;
            Ok(serde_json::to_value(probe_remote_node(ep)?)?)
        }
        "loopbridge_bench_asm" => {
            let dim = args["dim"].as_u64().unwrap_or(128) as u32;
            let asm_dir = repo_root.join("asm");
            let bin = ensure_asm_kernel_built(&asm_dir)?;
            let tmp = std::env::temp_dir().join(format!("loopbridge_mcp_{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp);
            fs::create_dir_all(&tmp)?;
            let model_p = tmp.join("mcp.optloop");
            write_synthetic_optloop(&model_p, dim, 2, 3, 1, true)?;
            let k1 = run_asm_kernel(&bin, &model_p, 1, None)?;
            let k2 = run_asm_kernel(&bin, &model_p, 2, None)?;
            let k4 = run_asm_kernel(&bin, &model_p, 4, None)?;
            let _ = fs::remove_dir_all(&tmp);
            Ok(json!({ "dim": dim, "k1": k1, "k2": k2, "k4": k4 }))
        }
        "loopbridge_restart_gate" => {
            let desc = DeltaPatchDescriptor {
                patch_id: "mcp-eval".into(),
                base_model_name: "candidate".into(),
                base_model_sha256: "immutable-sha".into(),
                model_params_billions: args["model_params_billions"].as_f64().unwrap_or(0.0) as f32,
                target_layer: 8,
                edit_kind: WeightEditKind::Rank1DirSub,
                alpha: 0.25,
                dim: 4096,
            };
            let eval = PairedEvalOutcome {
                paired_tasks: args["paired_tasks"].as_u64().unwrap_or(0) as u32,
                base_score_pct: args["base_score_pct"].as_f64().unwrap_or(0.0) as f32,
                candidate_score_pct: args["candidate_score_pct"].as_f64().unwrap_or(0.0) as f32,
                regressions: args["regressions"].as_u64().unwrap_or(0) as u32,
                nan_or_inf_detected: args["nan_or_inf_detected"].as_bool().unwrap_or(false),
                base_sha256_after_eval: "immutable-sha".into(),
            };
            Ok(serde_json::to_value(RestartTestGate::evaluate(
                &desc, &eval, false,
            ))?)
        }
        "loopbridge_baremetal_selftest" => {
            let os_dir = repo_root.join("os");
            let out = Command::new("make")
                .args(["-C", os_dir.to_str().unwrap_or("os"), "test-qemu"])
                .output()
                .context("failed running bare-metal QEMU selftest")?;
            Ok(json!({
                "success": out.status.success(),
                "stdout": String::from_utf8_lossy(&out.stdout),
                "stderr": String::from_utf8_lossy(&out.stderr),
            }))
        }
        "loopbridge_bridge_calibrate_demo" => {
            let d_source = args["d_source"].as_u64().unwrap_or(16) as usize;
            let d_target = args["d_target"].as_u64().unwrap_or(32) as usize;
            let simulate_sink = args["simulate_sink_collapse"].as_bool().unwrap_or(false);
            let test_chain = args["test_hub_chain"].as_bool().unwrap_or(true);
            let rep = crate::bridge::run_synthetic_bridge_demo(
                d_source,
                d_target,
                simulate_sink,
                test_chain,
            )?;
            Ok(serde_json::to_value(rep)?)
        }
        "loopbridge_bridge_check_architecture" => {
            let q = args["query"].as_str().unwrap_or("").to_ascii_lowercase();
            let all = crate::bridge::verified_architecture_catalog();
            let filtered: Vec<_> = if q.is_empty() {
                all
            } else {
                all.into_iter()
                    .filter(|m| {
                        m.model_id.to_ascii_lowercase().contains(&q)
                            || m.architecture_kind.to_ascii_lowercase().contains(&q)
                            || m.notes.to_ascii_lowercase().contains(&q)
                    })
                    .collect()
            };
            Ok(serde_json::to_value(filtered)?)
        }
        _ => anyhow::bail!("unknown tool `{name}`"),
    }
}

/// Register `loopbridge mcp` into Antigravity CLI (`agy`) MCP config paths idempotently.
pub fn register_with_agy(bin_path: &Path, repo_root: &Path, apply: bool) -> Result<Vec<PathBuf>> {
    let home = std::env::var("HOME").context("HOME environment variable not set")?;
    let targets = vec![
        PathBuf::from(&home).join(".gemini/config/mcp_config.json"),
        PathBuf::from(&home).join(".gemini/antigravity/mcp_config.json"),
    ];
    let entry = json!({
        "command": bin_path.display().to_string(),
        "args": ["mcp", "--repo-root", repo_root.display().to_string()]
    });

    if !apply {
        return Ok(targets);
    }

    for cfg_path in &targets {
        if let Some(parent) = cfg_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut root: Value = if cfg_path.exists() {
            serde_json::from_str(&fs::read_to_string(cfg_path)?).unwrap_or_else(|_| json!({}))
        } else {
            json!({})
        };
        if !root.is_object() {
            root = json!({});
        }
        let servers = root
            .as_object_mut()
            .unwrap()
            .entry("mcpServers")
            .or_insert_with(|| json!({}));
        if let Some(obj) = servers.as_object_mut() {
            obj.insert("loopbridge".to_string(), entry.clone());
        }
        fs::write(cfg_path, serde_json::to_string_pretty(&root)?)?;
    }
    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_initialize_list_and_cluster_plan_call() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let init = handle_mcp_request(
            &json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }),
            &root,
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "loopbridge");

        let list = handle_mcp_request(
            &json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
            &root,
        )
        .unwrap();
        assert!(list["result"]["tools"].as_array().unwrap().len() >= 7);

        let call = handle_mcp_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "loopbridge_cluster_plan",
                    "arguments": { "total_layers": 24, "model_total_mib": 4000, "include_edge_arm64": true }
                }
            }),
            &root,
        )
        .unwrap();
        assert_eq!(call["result"]["isError"], false);
        let text = call["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("edge-arm64-4gb"));
    }
}

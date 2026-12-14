//! `loopbridge` — Looped-Transformer Assembly, Cross-Model Latent Bridging,
//! Heterogeneous Cluster Node, Bare-Metal Ring-0 OS Runner, and Antigravity (`agy`) MCP Server.

#![forbid(unsafe_code)]

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use loopbridge::cluster::{
    probe_remote_node, run_distributed_pipeline, serve_worker_listener, split_optloop_into_shards,
    upload_shard_to_node, ClusterNodeSpec, ClusterPlanner, WorkerNodeConfig,
};
use loopbridge::http_api::serve_http;
use loopbridge::inhabit::{
    write_optpatch_binary, DeltaPatchDescriptor, InhabitationPlan, OnlineAdvisorConfig,
    WeightEditKind,
};
use loopbridge::kernel_bridge::{ensure_asm_kernel_built, run_asm_kernel, write_synthetic_optloop};
use loopbridge::mcp::{register_with_agy, run_mcp_stdio};
use loopbridge::silicon::SiliconAssessment;
use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use sysopt::SystemProfile;

#[derive(Parser)]
#[command(
    name = "loopbridge",
    version,
    about = "loopbridge (llm.asm 08-looped-bridge-cluster) — Bare-metal x86-64/AArch64 looped kernels, cross-model latent bridging, heterogeneous TCP cluster, and MCP interface"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Probe live CPU SIMD, GPU ISA, VRAM contention, ASM eligibility & Looped K-depth schedule.
    Probe {
        #[arg(long)]
        json: bool,
        #[arg(long, default_value_t = 75.0)]
        max_gpu_busy: f32,
    },
    /// Synthesize the 5-layer hardware-to-runtime stack plan for this machine.
    Plan {
        #[arg(long)]
        json: bool,
        #[arg(long)]
        live_online: bool,
        #[arg(long, default_value_t = 75.0)]
        max_gpu_busy: f32,
    },
    /// Print a hardware-grounded prompt for online bleeding-edge LLM model/runtime assessment.
    OnlinePrompt {
        #[arg(long, default_value_t = 75.0)]
        max_gpu_busy: f32,
    },
    /// Assemble & benchmark the zero-libc x86-64 AVX2 looped + Restart-Test kernel on live silicon.
    BenchAsm {
        #[arg(long, default_value_t = 256)]
        dim: u32,
        #[arg(long, default_value = "./asm")]
        asm_dir: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Build & boot the 14 KB zero-Linux x86-64 Ring-0 bare-metal OS inside QEMU.
    BootOs {
        #[arg(long, default_value = "./os")]
        os_dir: PathBuf,
        /// Run interactive COM1 serial shell instead of automated selftest.
        #[arg(long)]
        interactive: bool,
    },
    /// Run as a TCP pipeline-parallel shard worker node (x86-64 or AArch64 / rooted Android).
    Node {
        #[arg(long, default_value = "127.0.0.1:7332")]
        bind: String,
        #[arg(long, default_value = "local-node")]
        id: String,
        /// Command to invoke local zero-libc ASM kernel (space-separated, e.g. `./asm/loopbridge-asm` or `qemu-aarch64 ./asm/loopbridge-asm-a64`).
        #[arg(long, default_value = "./asm/loopbridge-asm")]
        kernel_cmd: String,
        #[arg(long)]
        arch: Option<String>,
        #[arg(long, default_value = "/tmp/loopbridge-node")]
        work_dir: PathBuf,
    },
    /// Plan, probe, or execute a heterogeneous multi-device pipeline-parallel cluster.
    Cluster {
        #[command(subcommand)]
        action: ClusterCmd,
    },
    /// Serve the Model Context Protocol (MCP) JSON-RPC 2.0 interface over stdio for Antigravity (`agy`).
    Mcp {
        #[arg(long, default_value = ".")]
        repo_root: PathBuf,
    },
    /// Print or install Antigravity CLI (`agy`) MCP registration into ~/.gemini/{config,antigravity}/mcp_config.json.
    AgyRegister {
        #[arg(long)]
        apply: bool,
        #[arg(long, default_value = ".")]
        repo_root: PathBuf,
    },
    /// Serve the loopback HTTP/JSON control bridge (`GET /health`, `/v1/silicon`, `/v1/plan`, `/v1/cluster/edge-preset`, `/v1/bridge/architectures`).
    Serve {
        #[arg(long, default_value = "127.0.0.1:7331")]
        bind: String,
    },
    /// Cross-model latent bridging ("Plato's Key" Procrustes, Whitened Procrustes, Rescaled Ridge, RISE RSV, and Dec 2026 architecture compatibility audit).
    Bridge {
        #[command(subcommand)]
        action: BridgeCmd,
    },
}

#[derive(Subcommand)]
enum BridgeCmd {
    /// Run closed-form cross-model calibration demo (including Position-0 attention-sink collapse & Platonic Hub A->Hub->B chaining).
    Demo {
        #[arg(long, default_value_t = 16)]
        d_source: usize,
        #[arg(long, default_value_t = 32)]
        d_target: usize,
        /// Inject a Position-0 attention-sink anisotropy spike (`PR ~ 1.01`) to test WhitenedProcrustes recovery.
        #[arg(long)]
        simulate_sink: bool,
        /// Also test analytical Platonic Hub chaining (`A -> Hub -> B`).
        #[arg(long)]
        test_chain: bool,
        #[arg(long)]
        json: bool,
    },
    /// Display verified Dec 2026 model architectures (MoE/PLE bottlenecks vs clean-dense latent-loop targets).
    Architectures {
        #[arg(long)]
        query: Option<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ClusterCmd {
    /// Compute capacity-weighted heterogeneous layer sharding (includes optional 4 GiB ARM64 edge preset).
    Plan {
        #[arg(long, default_value = "SenseNova-Loop-9B-Q4")]
        model: String,
        #[arg(long, default_value_t = 32)]
        layers: u32,
        #[arg(long, default_value_t = 5800)]
        size_mib: u64,
        #[arg(long, default_value_t = 4096)]
        dim: u32,
        /// Include a generic 4 GiB LPDDR4X ARMv8-A edge worker preset node (`edge-arm64-4gb`).
        #[arg(long)]
        include_edge_arm64: bool,
        #[arg(long)]
        json: bool,
    },
    /// Probe a live remote loopbridge TCP shard node (e.g. `127.0.0.1:7332` via `adb forward`).
    ProbeNode {
        endpoint: String,
        #[arg(long)]
        json: bool,
    },
    /// Distribute a synthetic `OPTLOOP1` model across live TCP worker endpoints and run pipeline inference.
    DemoRun {
        /// Ordered comma-separated worker endpoints (e.g. `127.0.0.1:7332,127.0.0.1:7333`).
        #[arg(long)]
        nodes: String,
        #[arg(long, default_value_t = 128)]
        dim: u32,
        #[arg(long, default_value_t = 6)]
        layers: u32,
        #[arg(long, default_value_t = 1)]
        k: u32,
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cmd = cli.command.unwrap_or(Commands::Plan {
        json: false,
        live_online: false,
        max_gpu_busy: 75.0,
    });

    match cmd {
        Commands::Probe { json, max_gpu_busy } => {
            let profile = SystemProfile::detect(Path::new("."), Path::new("."));
            let assess = SiliconAssessment::assess(&profile, max_gpu_busy);
            if json {
                println!("{}", serde_json::to_string_pretty(&assess)?);
            } else {
                println!("=== loopbridge Silicon Probe ({}) ===", profile.hostname);
                println!("Tier:           {}", assess.tier.as_str());
                println!(
                    "GPU / ISA:      {} [{}] ({} MiB free / {} MiB total, {:.1}% used, contended={})",
                    assess.best_gpu_name.as_deref().unwrap_or("None"),
                    assess.gpu_isa.as_str(),
                    assess.vram_free_mib,
                    assess.vram_total_mib,
                    assess.vram_occupancy_pct,
                    assess.vram_contended,
                );
                println!(
                    "CPU / RAM:      {} ({}c/{}t, SIMD: {}) | {:.2}/{:.2} GiB RAM | ASM eligible: {}",
                    profile.cpu.model_name,
                    profile.cpu.physical_cores,
                    profile.cpu.logical_cores,
                    assess.simd_tier,
                    assess.ram_avail_gib,
                    assess.ram_total_gib,
                    assess.asm_kernel_eligible,
                );
                println!(
                    "Looped Dial:    K={} (reflex) / K={} (std) / K={} (deep) | last_loop_kv={} | >=27B self-rewrite safe={}",
                    assess.looped_schedule.reflex_k,
                    assess.looped_schedule.standard_k,
                    assess.looped_schedule.deep_audit_k,
                    assess.looped_schedule.last_loop_kv_only,
                    assess.looped_schedule.self_rewriting_scale_safe,
                );
                println!("Runtime:        {}", assess.recommended_runtime);
                if !assess.recommended_local_models.is_empty() {
                    println!(
                        "Models:         {} ({}, ctx {})",
                        assess.recommended_local_models.join(" | "),
                        assess.recommended_quant,
                        assess.recommended_context_tokens,
                    );
                }
                if !assess.recommended_clean_dense_latent_targets.is_empty() {
                    println!(
                        "Clean Dense:    {}",
                        assess.recommended_clean_dense_latent_targets.join(" | ")
                    );
                }
            }
        }

        Commands::Plan {
            json,
            live_online,
            max_gpu_busy,
        } => {
            let profile = SystemProfile::detect(Path::new("."), Path::new("."));
            let assess = SiliconAssessment::assess(&profile, max_gpu_busy);
            let online = if live_online {
                let Some(cfg) = OnlineAdvisorConfig::from_env() else {
                    bail!(
                        "set LOOPBRIDGE_ONLINE_ENDPOINT (and OPENROUTER_API_KEY or LOOPBRIDGE_API_KEY_ENV) to use --live-online, or run `loopbridge online-prompt`"
                    );
                };
                Some(InhabitationPlan::query_online_bleeding_edge(&cfg, &assess)?)
            } else {
                None
            };
            let plan = InhabitationPlan::build(assess, online);
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                println!("=== loopbridge 5-Layer Hardware-to-Runtime Plan ===");
                for layer in &plan.execution_stack {
                    println!("  {layer}");
                }
                if let Some(ref advice) = plan.online_bleeding_edge_advice {
                    println!("\n--- Live Online Bleeding-Edge Assessment ---\n{advice}");
                } else {
                    println!("\nTip: run `loopbridge online-prompt` or set LOOPBRIDGE_ONLINE_ENDPOINT + `--live-online` to refresh from online bleeding-edge intelligence.");
                }
            }
        }

        Commands::OnlinePrompt { max_gpu_busy } => {
            let profile = SystemProfile::detect(Path::new("."), Path::new("."));
            let assess = SiliconAssessment::assess(&profile, max_gpu_busy);
            println!("{}", assess.render_online_bleeding_edge_prompt());
        }

        Commands::BenchAsm { dim, asm_dir, json } => {
            let bin = ensure_asm_kernel_built(&asm_dir)?;
            let tmp = std::env::temp_dir().join(format!("loopbridge_bench_{}", std::process::id()));
            let _ = fs::remove_dir_all(&tmp);
            fs::create_dir_all(&tmp)?;
            let model_path = tmp.join("bench.optloop");
            let patch_path = tmp.join("rank1.optpatch");

            write_synthetic_optloop(&model_path, dim, 2, 4, 2, true)?;
            let k1 = run_asm_kernel(&bin, &model_path, 1, None)?;
            let k2 = run_asm_kernel(&bin, &model_path, 2, None)?;
            let k4 = run_asm_kernel(&bin, &model_path, 4, None)?;

            let unit_val = 1.0f32 / (dim as f32).sqrt();
            let desc = DeltaPatchDescriptor {
                patch_id: "bench-rank1".into(),
                base_model_name: "synthetic-optloop".into(),
                base_model_sha256: "synthetic".into(),
                model_params_billions: 27.0,
                target_layer: 3,
                edit_kind: WeightEditKind::Rank1DirSub,
                alpha: 0.25,
                dim,
            };
            write_optpatch_binary(&desc, &vec![unit_val; dim as usize], &patch_path)?;
            let patched = run_asm_kernel(&bin, &model_path, 2, Some(&patch_path))?;
            let restart = run_asm_kernel(&bin, &model_path, 2, None)?;
            let restart_test_passed =
                patched.cksum_hex != k2.cksum_hex && restart.cksum_hex == k2.cksum_hex;

            let _ = fs::remove_dir_all(&tmp);

            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "binary": bin.display().to_string(),
                        "k1": k1,
                        "k2": k2,
                        "k4": k4,
                        "patched_k2": patched,
                        "restart_test_passed": restart_test_passed,
                    }))?
                );
            } else {
                println!(
                    "=== loopbridge Zero-libc x86-64 AVX2 Kernel Benchmark (dim={dim}, 2+4xK+2, 2-stream mHC) ==="
                );
                println!(
                    "  K=1 (reflex):   {:>5} us | layers={:<2} | kv_writes={} (constant) | cksum={}",
                    k1.elapsed_us, k1.layers_exec, k1.kv_writes, k1.cksum_hex
                );
                println!(
                    "  K=2 (standard): {:>5} us | layers={:<2} | kv_writes={} (constant) | cksum={}",
                    k2.elapsed_us, k2.layers_exec, k2.kv_writes, k2.cksum_hex
                );
                println!(
                    "  K=4 (deep):     {:>5} us | layers={:<2} | kv_writes={} (constant) | cksum={}",
                    k4.elapsed_us, k4.layers_exec, k4.kv_writes, k4.cksum_hex
                );
                println!(
                    "  K=2 + .optpatch:{:>5} us | applied={}x | cksum={} (differs from base)",
                    patched.elapsed_us, patched.patch_applied, patched.cksum_hex
                );
                println!(
                    "  Restart Test:   {} (unpatched restart cksum={} == base)",
                    if restart_test_passed { "PASS" } else { "FAIL" },
                    restart.cksum_hex
                );
            }
        }

        Commands::BootOs {
            os_dir,
            interactive,
        } => {
            if interactive {
                let build_status = Command::new("make")
                    .args(["-s", "-C", os_dir.to_str().unwrap_or("os"), "all"])
                    .status()
                    .context("failed building bare-metal OS kernel via `make`")?;
                if !build_status.success() {
                    bail!("building bare-metal OS failed with {build_status}");
                }
                let qemu =
                    std::env::var("QEMU").unwrap_or_else(|_| "qemu-system-x86_64".to_string());
                let kernel_path = os_dir.join("loopbridge-os.elf");
                let status = Command::new(&qemu)
                    .args([
                        "-cpu",
                        "max",
                        "-m",
                        "128M",
                        "-kernel",
                        kernel_path.to_str().unwrap_or("./os/loopbridge-os.elf"),
                        "-display",
                        "none",
                        "-serial",
                        "mon:stdio",
                        "-nic",
                        "none",
                        "-no-reboot",
                    ])
                    .stdin(Stdio::inherit())
                    .stdout(Stdio::inherit())
                    .stderr(Stdio::inherit())
                    .status()
                    .with_context(|| {
                        format!("failed launching `{qemu}` for interactive Ring-0 OS")
                    })?;
                if !status.success() {
                    bail!("interactive Ring-0 OS exited with {status}");
                }
            } else {
                let status = Command::new("make")
                    .args(["-C", os_dir.to_str().unwrap_or("os"), "test-qemu"])
                    .status()
                    .context("failed invoking `make` for bare-metal OS selftest")?;
                if !status.success() {
                    bail!("bare-metal OS target `test-qemu` exited with {status}");
                }
            }
        }

        Commands::Node {
            bind,
            id,
            kernel_cmd,
            arch,
            work_dir,
        } => {
            let listener = TcpListener::bind(&bind)
                .with_context(|| format!("failed binding worker node to {bind}"))?;
            let cfg = WorkerNodeConfig {
                node_id: id,
                bind_addr: bind.clone(),
                kernel_cmd: kernel_cmd.split_whitespace().map(str::to_string).collect(),
                work_dir,
                reported_arch: arch.unwrap_or_else(|| std::env::consts::ARCH.to_string()),
            };
            println!(
                "[loopbridge-node] Listening on {} (id={}, arch={}, kernel={:?})",
                bind, cfg.node_id, cfg.reported_arch, cfg.kernel_cmd
            );
            serve_worker_listener(listener, &cfg, None)?;
        }

        Commands::Cluster { action } => match action {
            ClusterCmd::Plan {
                model,
                layers,
                size_mib,
                dim,
                include_edge_arm64,
                json,
            } => {
                let mut nodes = vec![ClusterNodeSpec::from_local_host(
                    "local-host",
                    "127.0.0.1:7332",
                )];
                if include_edge_arm64 {
                    nodes.push(ClusterNodeSpec::edge_arm64_4gb("127.0.0.1:7333"));
                }
                let plan = ClusterPlanner::plan_pipeline(model, layers, size_mib, dim, &nodes)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&plan)?);
                } else {
                    println!(
                        "=== Heterogeneous Pipeline-Parallel Plan: {} ({}L, {} MiB, fits={}) ===",
                        plan.model_name,
                        plan.total_layers,
                        plan.model_total_mib,
                        plan.fits_in_cluster
                    );
                    for a in &plan.assignments {
                        println!(
                            "  - {:<24} [{}] {:<16} layers {:>2}..{:<2} ({:>2}L, ~{} MiB / {} MiB safe budget)",
                            a.node_id,
                            a.arch,
                            a.endpoint,
                            a.start_layer,
                            a.end_layer,
                            a.layer_count,
                            a.estimated_shard_mib,
                            a.budget_mib,
                        );
                    }
                    for n in &plan.notes {
                        println!("  Note: {n}");
                    }
                }
            }
            ClusterCmd::ProbeNode { endpoint, json } => {
                let spec = probe_remote_node(&endpoint)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&spec)?);
                } else {
                    println!(
                        "Node `{}` ({}) @ {} | usable RAM={} MiB | VRAM={} MiB | ISA={} | BW~{:.1} GB/s",
                        spec.id,
                        spec.arch,
                        spec.endpoint,
                        spec.usable_ram_mib,
                        spec.vram_mib,
                        spec.isa,
                        spec.est_bandwidth_gbps
                    );
                }
            }
            ClusterCmd::DemoRun {
                nodes,
                dim,
                layers,
                k,
                json,
            } => {
                let eps: Vec<String> = nodes
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if eps.is_empty() {
                    bail!("provide at least one worker endpoint via --nodes");
                }
                let tmp =
                    std::env::temp_dir().join(format!("loopbridge_cdemo_{}", std::process::id()));
                let _ = fs::remove_dir_all(&tmp);
                fs::create_dir_all(&tmp)?;
                let full_p = tmp.join("full.optloop");
                write_synthetic_optloop(&full_p, dim, layers, 0, 0, false)?;
                let full_bytes = fs::read(&full_p)?;
                let n = eps.len() as u32;
                let base_per = layers / n;
                let rem = layers % n;
                let mut splits = Vec::new();
                let mut cur = 0u32;
                for i in 0..n {
                    let cnt = base_per + u32::from(i < rem);
                    splits.push((cur, cur + cnt));
                    cur += cnt;
                }
                let shards = split_optloop_into_shards(&full_bytes, &splits)?;
                for (ep, shard) in eps.iter().zip(shards.iter()) {
                    upload_shard_to_node(ep, shard)?;
                }
                let (trace, final_state) = run_distributed_pipeline(&eps, k)?;
                let _ = fs::remove_dir_all(&tmp);

                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "hops": trace,
                            "final_state_bytes": final_state.len(),
                        }))?
                    );
                } else {
                    println!(
                        "=== Distributed Pipeline Forward Complete ({} hops, final state={} bytes) ===",
                        trace.len(),
                        final_state.len()
                    );
                    for (id, arch, run) in &trace {
                        println!(
                            "  -> {:<20} [{}] layers={} us={} cksum={}",
                            id, arch, run.layers_exec, run.elapsed_us, run.cksum_hex
                        );
                    }
                }
            }
        },

        Commands::Mcp { repo_root } => {
            run_mcp_stdio(&repo_root)?;
        }

        Commands::AgyRegister { apply, repo_root } => {
            let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("loopbridge"));
            let abs_root = fs::canonicalize(&repo_root).unwrap_or(repo_root);
            let targets = register_with_agy(&exe, &abs_root, apply)?;
            println!("Antigravity CLI (`agy`) one-line registration command:");
            println!(
                "  agy mcp add loopbridge -- {} mcp --repo-root {}",
                exe.display(),
                abs_root.display()
            );
            if apply {
                for t in targets {
                    println!("[ok] Registered `loopbridge` MCP server in {}", t.display());
                }
            } else {
                println!("\nPass `--apply` to write directly into:");
                for t in targets {
                    println!("  - {}", t.display());
                }
            }
        }

        Commands::Serve { bind } => {
            println!("[loopbridge-http] Listening on http://{bind} (loopback control bridge)");
            serve_http(&bind, None)?;
        }

        Commands::Bridge { action } => match action {
            BridgeCmd::Demo {
                d_source,
                d_target,
                simulate_sink,
                test_chain,
                json,
            } => {
                let rep = loopbridge::bridge::run_synthetic_bridge_demo(
                    d_source,
                    d_target,
                    simulate_sink,
                    test_chain,
                )?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!(
                        "=== loopbridge Cross-Model Latent Bridge Demo ({} -> {}, sink_collapse={}) ===",
                        rep.d_source, rep.d_target, rep.simulate_sink_collapse
                    );
                    println!(
                        "Geometry:  PR_src={:.2}, PR_tgt={:.2}, Linear CKA={:.3} | sink_risk=({}, {})",
                        rep.geometry.source_participation_ratio,
                        rep.geometry.target_participation_ratio,
                        rep.geometry.linear_cka,
                        rep.geometry.source_sink_collapse_risk,
                        rep.geometry.target_sink_collapse_risk,
                    );
                    println!("Advice:    {}", rep.geometry.recommendation);
                    println!(
                        "  Plato's Key (ProcrustesVar): ctr_cos={:.4} | R2={:.4} | ChStdR={:.4} | norm={:.3} | RSV={:.0}%",
                        rep.procrustes_metrics.centered_cosine,
                        rep.procrustes_metrics.r2,
                        rep.procrustes_metrics.channel_std_corr,
                        rep.procrustes_metrics.norm_ratio,
                        rep.procrustes_metrics.rsv_pass_rate * 100.0,
                    );
                    println!(
                        "  Plato's Imprint (Whitened):  ctr_cos={:.4} | R2={:.4} | ChStdR={:.4} | norm={:.3} | RSV={:.0}%",
                        rep.whitened_metrics.centered_cosine,
                        rep.whitened_metrics.r2,
                        rep.whitened_metrics.channel_std_corr,
                        rep.whitened_metrics.norm_ratio,
                        rep.whitened_metrics.rsv_pass_rate * 100.0,
                    );
                    println!(
                        "  ComfyUI (Rescaled Ridge):    ctr_cos={:.4} | R2={:.4} | ChStdR={:.4} | norm={:.3} | RSV={:.0}%",
                        rep.ridge_metrics.centered_cosine,
                        rep.ridge_metrics.r2,
                        rep.ridge_metrics.channel_std_corr,
                        rep.ridge_metrics.norm_ratio,
                        rep.ridge_metrics.rsv_pass_rate * 100.0,
                    );
                    if let Some(ref hub) = rep.hub_chain_metrics {
                        println!(
                            "  Platonic Hub (A->Hub->B):    ctr_cos={:.4} | R2={:.4} | ChStdR={:.4} | norm={:.3} | RSV={:.0}%",
                            hub.centered_cosine,
                            hub.r2,
                            hub.channel_std_corr,
                            hub.norm_ratio,
                            hub.rsv_pass_rate * 100.0,
                        );
                    }
                }
            }
            BridgeCmd::Architectures { query, json } => {
                let q = query.unwrap_or_default().to_ascii_lowercase();
                let list: Vec<_> = loopbridge::bridge::verified_architecture_catalog()
                    .into_iter()
                    .filter(|m| {
                        q.is_empty()
                            || m.model_id.to_ascii_lowercase().contains(&q)
                            || m.architecture_kind.to_ascii_lowercase().contains(&q)
                            || m.notes.to_ascii_lowercase().contains(&q)
                    })
                    .collect();
                if json {
                    println!("{}", serde_json::to_string_pretty(&list)?);
                } else {
                    println!("=== Verified Late-2026 Model Latent-Loop & Bridge Compatibility ===");
                    for m in &list {
                        println!(
                            "- {} [dense={}, PLE={}, looped={}, direct_latent_loop={}]",
                            m.model_id,
                            m.is_dense,
                            m.has_ple_ngram_table,
                            m.is_natively_looped,
                            m.direct_coconut_latent_loop_ready,
                        );
                        println!("    Arch:  {}", m.architecture_kind);
                        println!("    Notes: {}", m.notes);
                    }
                }
            }
        },
    }

    Ok(())
}

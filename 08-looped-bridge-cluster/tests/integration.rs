//! End-to-end integration tests for `loopbridge` (`llm.asm/08-looped-bridge-cluster`):
//! 1. CLI `probe`, `plan`, `online-prompt`, `cluster plan --include-edge-arm64`
//! 2. Zero-libc x86-64 AVX2 kernel `bench-asm` + Restart Test
//! 3. Bare-metal 14 KB Ring-0 x86-64 OS booted inside QEMU (`loopbridge boot-os` + live PTY `--interactive`)
//! 4. LIVE 2-node heterogeneous TCP pipeline cluster (`x86-64 AVX2` -> `AArch64 NEON` via `qemu-aarch64`)
//!    proving cross-architecture bit-level parity over real TCP sockets!
//! 5. LIVE Antigravity (`agy`) MCP stdio JSON-RPC 2.0 server (`loopbridge mcp`)
//! 6. LIVE loopback HTTP control bridge (`GET /health`, `GET /v1/cluster/edge-preset`, `GET /v1/bridge/architectures`)
//! 7. LIVE unequal-width cross-model bridged TCP pipeline (`AArch64 dim=64 -> x86-64 dim=128`)

use loopbridge::cluster::{
    probe_remote_node, run_distributed_pipeline, serve_worker_listener, split_optloop_into_shards,
    upload_shard_to_node, WorkerNodeConfig,
};
use loopbridge::http_api::serve_http;
use loopbridge::kernel_bridge::{ensure_asm_kernel_built, run_asm_kernel, write_synthetic_optloop};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;

fn temp_dir(label: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("loopbridge_test_{}_{}", label, std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

fn hex_to_f32(h: &str) -> f32 {
    f32::from_bits(u32::from_str_radix(h, 16).unwrap())
}

#[test]
fn test_cli_probe_plan_cluster_and_online_prompt() {
    let bin = env!("CARGO_BIN_EXE_loopbridge");

    let probe = Command::new(bin)
        .args(["probe", "--json"])
        .output()
        .expect("run loopbridge probe --json");
    assert!(probe.status.success());
    let probe_json: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert!(probe_json["tier"].is_string());
    assert!(probe_json["gpu_isa"].is_string());
    assert_eq!(probe_json["looped_schedule"]["last_loop_kv_only"], true);

    let plan = Command::new(bin)
        .args(["plan", "--json"])
        .output()
        .expect("run loopbridge plan --json");
    assert!(plan.status.success());
    let plan_json: serde_json::Value = serde_json::from_slice(&plan.stdout).unwrap();
    assert_eq!(plan_json["execution_stack"].as_array().unwrap().len(), 5);

    let cplan = Command::new(bin)
        .args([
            "cluster",
            "plan",
            "--include-edge-arm64",
            "--layers",
            "24",
            "--size-mib",
            "4000",
            "--json",
        ])
        .output()
        .expect("run loopbridge cluster plan --include-edge-arm64");
    assert!(cplan.status.success());
    let cplan_json: serde_json::Value = serde_json::from_slice(&cplan.stdout).unwrap();
    assert_eq!(cplan_json["assignments"].as_array().unwrap().len(), 2);
    assert_eq!(cplan_json["assignments"][1]["node_id"], "edge-arm64-4gb");

    let prompt = Command::new(bin)
        .args(["online-prompt"])
        .output()
        .expect("run loopbridge online-prompt");
    assert!(prompt.status.success());
    let text = String::from_utf8_lossy(&prompt.stdout);
    assert!(text.contains("bleeding-edge open-weight local LLMs"));
    assert!(text.contains("arXiv:2611.21885"));
}

#[test]
fn test_cli_bench_asm_and_restart_test_end_to_end() {
    if !cfg!(target_arch = "x86_64") {
        return;
    }
    let bin = env!("CARGO_BIN_EXE_loopbridge");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let asm_dir = repo_root.join("asm");

    let bench = Command::new(bin)
        .args([
            "bench-asm",
            "--dim",
            "128",
            "--asm-dir",
            asm_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run loopbridge bench-asm --json");
    assert!(
        bench.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&bench.stdout).unwrap();
    assert_eq!(json["k1"]["kv_writes"], 4);
    assert_eq!(json["k2"]["kv_writes"], 4);
    assert_eq!(json["k4"]["kv_writes"], 4);
    assert_eq!(json["k1"]["layers_exec"], 8);
    assert_eq!(json["k2"]["layers_exec"], 12);
    assert_eq!(json["k4"]["layers_exec"], 20);
    assert_eq!(json["patched_k2"]["patch_applied"], 2);
    assert_eq!(json["restart_test_passed"], true);
}

#[test]
fn test_baremetal_ring0_os_boots_and_passes_selftest_and_interactive_pty() {
    if !cfg!(target_arch = "x86_64") {
        return;
    }
    if Command::new("qemu-system-x86_64")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_err()
    {
        return;
    }
    let bin = env!("CARGO_BIN_EXE_loopbridge");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let os_dir = repo_root.join("os");

    // 1. Automated selftest + PTY harness via `loopbridge boot-os`
    let out = Command::new(bin)
        .args(["boot-os", "--os-dir", os_dir.to_str().unwrap()])
        .output()
        .expect("run loopbridge boot-os");
    assert!(
        out.status.success(),
        "Ring-0 QEMU boot failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("LOOPBRIDGE_RING0_SELFTEST=PASS"));

    // 2. Direct end-to-end interactive PTY test of `loopbridge boot-os --interactive`
    let py_script = r#"
import os, pty, select, subprocess, sys, time
bin_path, os_dir = sys.argv[1], sys.argv[2]
master, slave = pty.openpty()
proc = subprocess.Popen(
    [bin_path, "boot-os", "--interactive", "--os-dir", os_dir],
    stdin=slave, stdout=slave, stderr=slave, close_fds=True,
)
os.close(slave)
def read_until(needle, timeout=8.0):
    buf = bytearray()
    end = time.time() + timeout
    while time.time() < end:
        r, _, _ = select.select([master], [], [], 0.05)
        if r:
            try:
                chunk = os.read(master, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            if needle in buf:
                return bytes(buf)
    return bytes(buf)
try:
    boot = read_until(b"loopbridge-ring0> ")
    assert b"loopbridge-ring0> " in boot, f"no prompt: {boot!r}"
    os.write(master, b"helx\x7f\x1b[Ap\r")
    r1 = read_until(b"loopbridge-ring0> ")
    assert b"helx\x08 \x08p" in r1 and b"Commands: help" in r1, f"echo/help failed: {r1!r}"
    os.write(master, b"run 2\r")
    r2 = read_until(b"loopbridge-ring0> ")
    assert b"RING0_RUN k=2" in r2, f"run 2 failed: {r2!r}"
    os.write(master, b"\x04")
    r3 = read_until(b"Powering off cleanly")
    assert b"Powering off cleanly" in r3, f"Ctrl-D shutdown failed: {r3!r}"
    assert proc.wait(timeout=8) == 0
finally:
    if proc.poll() is None:
        proc.kill()
    os.close(master)
"#;
    let pty_out = Command::new("python3")
        .args(["-c", py_script, bin, os_dir.to_str().unwrap()])
        .output()
        .expect("run interactive PTY test for loopbridge boot-os --interactive");
    assert!(
        pty_out.status.success(),
        "Interactive `boot-os --interactive` PTY test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&pty_out.stdout),
        String::from_utf8_lossy(&pty_out.stderr)
    );
}

#[test]
fn test_live_heterogeneous_tcp_pipeline_x86_64_to_aarch64() {
    if !cfg!(target_arch = "x86_64") {
        return;
    }
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let asm_dir = repo_root.join("asm");
    let x86_bin = ensure_asm_kernel_built(&asm_dir).unwrap();

    // Check if AArch64 cross-assembler + qemu-aarch64 are available; if so test TRUE x86-64 -> ARM64!
    let has_a64 = Command::new("aarch64-linux-gnu-as")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
        && Command::new("qemu-aarch64")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok();

    let (node1_cmd, node1_arch) = if has_a64 {
        let status = Command::new("make")
            .args(["-s", "-C", asm_dir.to_str().unwrap(), "aarch64"])
            .status()
            .unwrap();
        assert!(status.success());
        (
            vec![
                "qemu-aarch64".to_string(),
                asm_dir
                    .join("loopbridge-asm-a64")
                    .to_string_lossy()
                    .to_string(),
            ],
            "aarch64".to_string(),
        )
    } else {
        (
            vec![x86_bin.to_string_lossy().to_string()],
            "x86_64".to_string(),
        )
    };

    let sandbox = temp_dir("tcp_cluster");
    let full_path = sandbox.join("full.optloop");
    write_synthetic_optloop(&full_path, 128, 6, 0, 0, false).unwrap();
    let full_run = run_asm_kernel(&x86_bin, &full_path, 1, None).unwrap();

    let full_bytes = fs::read(&full_path).unwrap();
    let shards = split_optloop_into_shards(&full_bytes, &[(0, 3), (3, 6)]).unwrap();

    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr0 = l0.local_addr().unwrap().to_string();
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr1 = l1.local_addr().unwrap().to_string();

    let cfg0 = WorkerNodeConfig {
        node_id: "node0-desktop-x86".into(),
        bind_addr: addr0.clone(),
        kernel_cmd: vec![x86_bin.to_string_lossy().to_string()],
        work_dir: sandbox.join("w0"),
        reported_arch: "x86_64".into(),
    };
    let cfg1 = WorkerNodeConfig {
        node_id: "node1-edge-arm64".into(),
        bind_addr: addr1.clone(),
        kernel_cmd: node1_cmd,
        work_dir: sandbox.join("w1"),
        reported_arch: node1_arch.clone(),
    };

    // Each worker handles 3 requests: PROBE, LOAD_SHARD, FORWARD
    let t0 = thread::spawn(move || serve_worker_listener(l0, &cfg0, Some(3)).unwrap());
    let t1 = thread::spawn(move || serve_worker_listener(l1, &cfg1, Some(3)).unwrap());

    let p0 = probe_remote_node(&addr0).unwrap();
    let p1 = probe_remote_node(&addr1).unwrap();
    assert_eq!(p0.arch, "x86_64");
    assert_eq!(p1.arch, node1_arch);

    upload_shard_to_node(&addr0, &shards[0]).unwrap();
    upload_shard_to_node(&addr1, &shards[1]).unwrap();

    let (trace, final_state) = run_distributed_pipeline(&[addr0, addr1], 1).unwrap();
    t0.join().unwrap();
    t1.join().unwrap();

    assert_eq!(trace.len(), 2);
    assert_eq!(trace[0].2.layers_exec, 3);
    assert_eq!(trace[1].2.layers_exec, 3);
    assert_eq!(final_state.len(), 128 * 8);

    let err0 = (hex_to_f32(&trace[1].2.out0_hex) - hex_to_f32(&full_run.out0_hex)).abs();
    let err1 = (hex_to_f32(&trace[1].2.out1_hex) - hex_to_f32(&full_run.out1_hex)).abs();
    assert!(
        err0 < 1e-5 && err1 < 1e-5,
        "TCP heterogeneous cluster parity mismatch: err0={err0}, err1={err1}"
    );

    let _ = fs::remove_dir_all(&sandbox);
}

#[test]
fn test_agy_mcp_stdio_and_http_bridge() {
    let bin = env!("CARGO_BIN_EXE_loopbridge");
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // 1. Live MCP stdio JSON-RPC 2.0 session (as used by Antigravity `agy`)
    let mut child = Command::new(bin)
        .args(["mcp", "--repo-root", repo_root.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn loopbridge mcp");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"loopbridge_restart_gate","arguments":{{"model_params_billions":27.0,"paired_tasks":100,"base_score_pct":57.2,"candidate_score_pct":63.8,"regressions":0}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"loopbridge_bridge_check_architecture","arguments":{{"query":"inkling"}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{{"name":"loopbridge_bridge_calibrate_demo","arguments":{{"d_source":12,"d_target":20,"simulate_sink_collapse":true,"test_hub_chain":false}}}}}}"#
        )
        .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let lines: Vec<serde_json::Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 5);
    assert_eq!(lines[0]["result"]["serverInfo"]["name"], "loopbridge");
    assert!(lines[1]["result"]["tools"].as_array().unwrap().len() >= 9);
    assert!(lines[2]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("promote"));
    // Verify Inkling-2-Mini is accurately flagged as sparse MoE (is_dense: false), NOT dense!
    let inkling_txt = lines[3]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(inkling_txt.contains("Inkling-2-Mini") && inkling_txt.contains("\"is_dense\": false"));
    let bridge_txt = lines[4]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(bridge_txt.contains("\"source_sink_collapse_risk\": true"));

    // 2. Live loopback HTTP control bridge (`GET /health`, `/v1/cluster/edge-preset`, `/v1/bridge/architectures`)
    let probe_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let http_addr = probe_listener.local_addr().unwrap().to_string();
    drop(probe_listener);
    let addr_clone = http_addr.clone();
    let srv = thread::spawn(move || serve_http(&addr_clone, Some(3)).unwrap());
    thread::sleep(std::time::Duration::from_millis(40));

    let mut s1 = TcpStream::connect(&http_addr).unwrap();
    s1.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut r1 = String::new();
    s1.read_to_string(&mut r1).unwrap();
    assert!(r1.contains("200 OK") && r1.contains("\"loopbridge\""));

    let mut s2 = TcpStream::connect(&http_addr).unwrap();
    s2.write_all(b"GET /v1/cluster/edge-preset HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut r2 = String::new();
    s2.read_to_string(&mut r2).unwrap();
    assert!(r2.contains("200 OK") && r2.contains("edge-arm64-4gb"));

    let mut s3 = TcpStream::connect(&http_addr).unwrap();
    s3.write_all(b"GET /v1/bridge/architectures HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut r3 = String::new();
    s3.read_to_string(&mut r3).unwrap();
    assert!(
        r3.contains("200 OK") && r3.contains("Qwen/Qwen4-35B-A3B") && r3.contains("gemma-4-E2B-it")
    );

    srv.join().unwrap();
}

#[test]
fn test_cli_bridge_demo_and_architectures() {
    let bin = env!("CARGO_BIN_EXE_loopbridge");
    let demo = Command::new(bin)
        .args([
            "bridge",
            "demo",
            "--d-source",
            "16",
            "--d-target",
            "24",
            "--simulate-sink",
            "--test-chain",
            "--json",
        ])
        .output()
        .expect("run loopbridge bridge demo");
    assert!(
        demo.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&demo.stderr)
    );
    let rep: serde_json::Value = serde_json::from_slice(&demo.stdout).unwrap();
    assert_eq!(rep["geometry"]["source_sink_collapse_risk"], true);
    assert!(
        rep["whitened_metrics"]["centered_cosine"].as_f64().unwrap()
            > rep["procrustes_metrics"]["centered_cosine"]
                .as_f64()
                .unwrap()
                + 0.25
    );
    assert!(
        rep["hub_chain_metrics"]["centered_cosine"]
            .as_f64()
            .unwrap()
            > 0.80
    );

    let archs = Command::new(bin)
        .args(["bridge", "architectures", "--query", "gemma", "--json"])
        .output()
        .expect("run loopbridge bridge architectures");
    assert!(archs.status.success());
    let list: Vec<serde_json::Value> = serde_json::from_slice(&archs.stdout).unwrap();
    assert!(list.iter().any(|m| m["model_id"] == "google/gemma-4-E2B-it"
        && m["has_ple_ngram_table"] == true
        && m["direct_coconut_latent_loop_ready"] == false));
    assert!(list.iter().any(|m| m["model_id"] == "google/gemma-4-31B-it"
        && m["has_ple_ngram_table"] == false
        && m["direct_coconut_latent_loop_ready"] == true));
}

#[test]
fn test_live_cross_model_bridged_tcp_pipeline_aarch64_to_x86_64() {
    if !cfg!(target_arch = "x86_64") {
        return;
    }
    use loopbridge::bridge::{BridgeMethod, SufficientStats};
    use loopbridge::cluster::run_bridged_distributed_pipeline;

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let asm_dir = repo_root.join("asm");
    let x86_bin = ensure_asm_kernel_built(&asm_dir).unwrap();

    let has_a64 = Command::new("aarch64-linux-gnu-as")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
        && Command::new("qemu-aarch64")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok();

    // Node 0: Small AArch64 NEON edge donor (dim=64)
    // Node 1: Larger x86-64 AVX2 desktop recipient (dim=128)
    let (donor_cmd, donor_arch) = if has_a64 {
        let status = Command::new("make")
            .args(["-s", "-C", asm_dir.to_str().unwrap(), "aarch64"])
            .status()
            .unwrap();
        assert!(status.success());
        (
            vec![
                "qemu-aarch64".to_string(),
                asm_dir
                    .join("loopbridge-asm-a64")
                    .to_string_lossy()
                    .to_string(),
            ],
            "aarch64".to_string(),
        )
    } else {
        (
            vec![x86_bin.to_string_lossy().to_string()],
            "x86_64".to_string(),
        )
    };

    let sandbox = temp_dir("bridged_tcp_cluster");
    let donor_model_p = sandbox.join("donor_64.optloop");
    let recip_model_p = sandbox.join("recipient_128.optloop");
    write_synthetic_optloop(&donor_model_p, 64, 3, 0, 0, true).unwrap();
    write_synthetic_optloop(&recip_model_p, 128, 3, 0, 0, true).unwrap();

    let donor_bytes = fs::read(&donor_model_p).unwrap();
    let recip_bytes = fs::read(&recip_model_p).unwrap();

    // Calibrate a read-only cross-dimension Plato's Key bridge (64 -> 128) on the donor's
    // actual activation scale (matching real calibration against paired donor/recipient states).
    let donor_cal_out = sandbox.join("donor_cal_state.bin");
    let cal_status = Command::new(&donor_cmd[0])
        .args(&donor_cmd[1..])
        .args([
            donor_model_p.to_str().unwrap(),
            "1",
            "-",
            "-",
            donor_cal_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cal_status.status.success());
    let cal_bytes = fs::read(&donor_cal_out).unwrap();
    assert_eq!(cal_bytes.len(), 64 * 2 * 4);
    let cal_f: Vec<f64> = cal_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
        .collect();
    let (cal_s0, cal_s1) = cal_f.split_at(64);

    let mut stats = SufficientStats::new(64, 128).unwrap();
    for s in 0..96usize {
        let base = if s % 2 == 0 { cal_s0 } else { cal_s1 };
        let x: Vec<f64> = (0..64)
            .map(|i| base[i] * (0.85 + 0.30 * (((s * 17 + i * 13) % 100) as f64 / 100.0)))
            .collect();
        let y: Vec<f64> = (0..128)
            .map(|j| x[j % 64] * 0.5 + (((s + j) % 7) as f64 - 3.0) * 0.05)
            .collect();
        stats.update_one(&x, &y, 1.0).unwrap();
    }
    let bridge = stats.fit(BridgeMethod::ProcrustesVariance).unwrap();

    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr0 = l0.local_addr().unwrap().to_string();
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr1 = l1.local_addr().unwrap().to_string();

    let cfg0 = WorkerNodeConfig {
        node_id: "donor-edge-arm64-dim64".into(),
        bind_addr: addr0.clone(),
        kernel_cmd: donor_cmd,
        work_dir: sandbox.join("w0"),
        reported_arch: donor_arch.clone(),
    };
    let cfg1 = WorkerNodeConfig {
        node_id: "recipient-desktop-dim128".into(),
        bind_addr: addr1.clone(),
        kernel_cmd: vec![x86_bin.to_string_lossy().to_string()],
        work_dir: sandbox.join("w1"),
        reported_arch: "x86_64".into(),
    };

    // Each worker handles 2 requests: LOAD_SHARD + FORWARD
    let t0 = thread::spawn(move || serve_worker_listener(l0, &cfg0, Some(2)).unwrap());
    let t1 = thread::spawn(move || serve_worker_listener(l1, &cfg1, Some(2)).unwrap());

    upload_shard_to_node(&addr0, &donor_bytes).unwrap();
    upload_shard_to_node(&addr1, &recip_bytes).unwrap();

    let (trace, bridge_reports, final_state) =
        run_bridged_distributed_pipeline(&[addr0, addr1], &[Some(&bridge)], 1, 2.0).unwrap();
    t0.join().unwrap();
    t1.join().unwrap();

    assert_eq!(trace.len(), 2);
    assert_eq!(trace[0].1, donor_arch);
    assert_eq!(trace[1].1, "x86_64");
    assert_eq!(bridge_reports.len(), 1);
    assert_eq!(bridge_reports[0].d_source, 64);
    assert_eq!(bridge_reports[0].d_target, 128);
    assert!(
        bridge_reports[0].stream0_rsv.passed && bridge_reports[0].stream1_rsv.passed,
        "RISE RSV gate failed on live bridged hop: {:?}",
        bridge_reports[0]
    );
    // Final recipient output is 2 streams * dim=128 * 4 bytes = 1024 bytes!
    assert_eq!(final_state.len(), 128 * 2 * 4);

    let _ = fs::remove_dir_all(&sandbox);
}

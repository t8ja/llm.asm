//! Safe Rust bridge to the pure zero-libc x86-64 assembly kernel (`asm/loopbridge-asm`).
//!
//! Keeps `#![forbid(unsafe_code)]` across the entire Rust crate while building, generating
//! `.optloop` + `.optpatch` binaries, running live benchmarks across looped depth `K = 1/2/4`,
//! and parsing structured telemetry from the isolated assembly process.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Parsed telemetry emitted by `asm/loopbridge-asm`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AsmKernelRun {
    pub dim: u32,
    pub k_loops: u32,
    pub layers_exec: u32,
    pub kv_writes: u32,
    pub mhc_enabled: bool,
    pub patch_kind: u32,
    pub patch_applied: u32,
    pub out0_hex: String,
    pub out1_hex: String,
    pub kv0_hex: String,
    pub cksum_hex: String,
    pub elapsed_us: u64,
}

/// Deterministic synthetic `.optloop` (`OPTLOOP1`) generator for on-device kernel benchmarking.
pub fn write_synthetic_optloop(
    out_path: &Path,
    dim: u32,
    n_in: u32,
    n_loop: u32,
    n_out: u32,
    mhc_enabled: bool,
) -> Result<()> {
    if dim == 0 || !dim.is_multiple_of(32) {
        bail!("dim must be a positive multiple of 32");
    }
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let n_blocks = (dim / 32) as usize;
    let total_layers = (n_in + n_loop + n_out) as usize;
    let layer_bytes = (dim as usize) * n_blocks * 36 + (dim as usize) * 4;
    let mut raw = Vec::with_capacity(64 + (dim as usize) * 4 + total_layers * layer_bytes);

    raw.extend_from_slice(b"OPTLOOP1");
    raw.extend_from_slice(&dim.to_le_bytes());
    raw.extend_from_slice(&n_in.to_le_bytes());
    raw.extend_from_slice(&n_loop.to_le_bytes());
    raw.extend_from_slice(&n_out.to_le_bytes());
    raw.extend_from_slice(&(u32::from(mhc_enabled)).to_le_bytes());
    raw.extend_from_slice(&0u32.to_le_bytes());
    // 2x2 doubly-stochastic Sinkhorn mHC matrix [[0.75, 0.25], [0.25, 0.75]]
    for m in [0.75f32, 0.25, 0.25, 0.75] {
        raw.extend_from_slice(&m.to_le_bytes());
    }
    raw.extend_from_slice(&0u64.to_le_bytes());
    raw.extend_from_slice(&0u64.to_le_bytes());

    // Deterministic xorshift64 pseudo-random stream (zero extra crates needed)
    let mut state: u64 = 0x51a7_c0de_f00d_beef;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // Initial state x0[dim]
    for _ in 0..dim {
        let v = ((next_u64() % 2000) as f32 / 1000.0) - 1.0;
        raw.extend_from_slice(&v.to_le_bytes());
    }

    // Per-layer Q8_0 weight matrices + FP32 biases
    for _ in 0..total_layers {
        for _ in 0..dim {
            for _ in 0..n_blocks {
                let s_w = 0.002f32 + ((next_u64() % 1000) as f32 / 100_000.0);
                raw.extend_from_slice(&s_w.to_le_bytes());
                for _ in 0..32 {
                    let q = ((next_u64() % 241) as i16 - 120) as i8;
                    raw.push(q as u8);
                }
            }
        }
        for _ in 0..dim {
            let b = ((next_u64() % 1000) as f32 / 10_000.0) - 0.05;
            raw.extend_from_slice(&b.to_le_bytes());
        }
    }

    fs::write(out_path, raw)
        .with_context(|| format!("failed writing synthetic model {}", out_path.display()))
}

/// Ensure `asm/loopbridge-asm` is built and return its path.
pub fn ensure_asm_kernel_built(asm_dir: &Path) -> Result<PathBuf> {
    let bin = asm_dir.join("loopbridge-asm");
    let out = Command::new("make")
        .args(["-s", "-C", asm_dir.to_str().unwrap_or("asm"), "all"])
        .output()
        .context("failed invoking `make` to assemble loopbridge-asm")?;
    if !out.status.success() {
        bail!(
            "assembling `loopbridge-asm` failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(bin)
}

/// Execute `loopbridge-asm` and parse its structured output line.
pub fn run_asm_kernel(
    bin: &Path,
    model: &Path,
    k_loops: u32,
    patch: Option<&Path>,
) -> Result<AsmKernelRun> {
    let mut cmd = Command::new(bin);
    cmd.arg(model).arg(k_loops.to_string());
    if let Some(p) = patch {
        cmd.arg(p);
    }
    let out = cmd
        .output()
        .with_context(|| format!("failed executing {}", bin.display()))?;
    if !out.status.success() {
        bail!(
            "{} exited with {}: {}",
            bin.display(),
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    parse_asm_output(&String::from_utf8_lossy(&out.stdout))
}

pub fn parse_asm_output(line: &str) -> Result<AsmKernelRun> {
    let mut parts = line.split_whitespace();
    let header = parts.next().unwrap_or("");
    if header != "LOOPBRIDGE_ASM" {
        bail!("unexpected kernel output header: `{line}`");
    }
    let mut map = HashMap::new();
    for tok in parts {
        if let Some((k, v)) = tok.split_once('=') {
            map.insert(k, v);
        }
    }
    let get_u32 = |k: &str| -> Result<u32> {
        map.get(k)
            .with_context(|| format!("missing field `{k}`"))?
            .parse::<u32>()
            .with_context(|| format!("invalid u32 `{k}`"))
    };
    let get_str = |k: &str| -> Result<String> {
        Ok(map
            .get(k)
            .with_context(|| format!("missing field `{k}`"))?
            .to_string())
    };
    let elapsed_us = map
        .get("elapsed_us")
        .context("missing `elapsed_us`")?
        .parse::<u64>()
        .context("invalid `elapsed_us`")?;

    Ok(AsmKernelRun {
        dim: get_u32("dim")?,
        k_loops: get_u32("k")?,
        layers_exec: get_u32("layers_exec")?,
        kv_writes: get_u32("kv_writes")?,
        mhc_enabled: get_u32("mhc")? != 0,
        patch_kind: get_u32("patch_kind")?,
        patch_applied: get_u32("patch_applied")?,
        out0_hex: get_str("out0_hex")?,
        out1_hex: get_str("out1_hex")?,
        kv0_hex: get_str("kv0_hex")?,
        cksum_hex: get_str("cksum_hex")?,
        elapsed_us,
    })
}

# 08 — `loopbridge`: Looped-Transformer ASM, Cross-Model Latent Bridging & Heterogeneous Clustering

Experimental companion ideas built on top of [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) — exploring **looped-transformer runtime depth scaling (`K = 1 | 2 | 4`)**, **Restart-Test immutable delta patches**, **Plato's Key / Whitened Procrustes / RISE RSV cross-model latent bridging**, **heterogeneous x86-64 ↔ AArch64 TCP pipeline sharding**, a **14 KB zero-Linux Ring-0 bare-metal x86-64 OS**, and an **MCP JSON-RPC 2.0** control server.

Built on [`t8ja/sysopt`](https://github.com/t8ja/sysopt), **`loopbridge`** integrates five self-contained, verified pillars:

1. **Bootable Bare-Metal x86-64 Ring-0 OS ([`os/baremetal_os.S`](os/baremetal_os.S), ~14 KB ELF — Zero Linux, Zero libc):**
   - Transitions cold silicon from 32-bit Protected Mode → **64-bit Long Mode with 2 MiB Huge-Page Identity Paging (0..1 GiB)**, brings up **AVX2+FMA directly in Ring 0 (`CR4.OSXSAVE + XCR0=0x7`)**, drives **COM1 16550 UART** with full raw-TTY console discipline (live echo, Backspace/DEL erase, ANSI CSI escape swallowing, CRLF dedup, `Ctrl-C` line cancel, `Ctrl-D` ACPI shutdown) + **VGA text mode**, and runs a Ring-0 AVX2 `Q8_0` Looped Transformer + Restart-Test selftest + interactive serial shell (`help`, `probe`, `run 1|2|4`, `patch on|off`, `selftest`, `shutdown`).
   - Verified live inside QEMU — both automated selftest and real raw-PTY interactive TTY session (`make -C os test-qemu` / `cargo run -- boot-os`).
2. **Multi-Arch Zero-libc Assembly Kernels ([`asm/loop_kernel.S`](asm/loop_kernel.S) & [`asm/aarch64/loop_kernel_a64.S`](asm/aarch64/loop_kernel_a64.S)):**
   - **x86-64 AVX2+FMA (`loopbridge-asm`, ~8.8 KB)** and **AArch64 baseline ARMv8.0-A NEON (`loopbridge-asm-a64`, ~4.7 KB)** — both 0 dynamic libraries, 0 libc, non-executable `GNU_STACK RW`.
   - Implements looped-transformer `K = 1 | 2 | 4` depth scaling with **last-loop-only KV caching** (*NVIDIA Dory 1.0*), **2-stream mHC Sinkhorn mixing** (*SenseNova-Loop-9B*), hardware-enforced **`PROT_READ` + `.optpatch` Restart-Test** overlays (*Fan et al. `arXiv:2611.21885`*), and binary `state_in`/`state_out` pipeline sharding.
   - **Bit-exact cross-architecture parity verified:** `x86-64 AVX2` → `1024B` state handoff → `AArch64 NEON` (`err0 = 0.00e+00`, `err1 = 0.00e+00`).
3. **Heterogeneous Model-Parallel Clustering ([`src/cluster.rs`](src/cluster.rs)) & Universal Android ARM64 Kit ([`targets/android-aarch64/`](targets/android-aarch64/)):**
   - Capacity-weighted **Pipeline-Parallel Layer Sharding** (`ClusterPlanner`) pairs desktops/laptops with low-RAM ARM64 edge nodes (e.g., generic 4 GiB ARMv8-A SBCs or rooted Android/LineageOS devices over USB-C `adb forward`, `<1 ms` RTT, `1–32 KiB`/hop).
   - Live binary-framed TCP worker (`LOOPCL01`, `loopbridge node`) & coordinator (`loopbridge cluster demo-run`) verified over real `x86-64 ↔ AArch64` TCP sockets.
4. **Cross-Model Latent Bridging ("Plato's Key" + Whitened Procrustes + RISE RSV, [`src/bridge.rs`](src/bridge.rs)):**
   - Pure-Rust (`#![forbid(unsafe_code)]`) float64 streaming `SufficientStats`, **Variance-Matched Semi-Orthogonal Procrustes** (*Plato's Key*), **Spectrally Whitened Procrustes** with **Position-0 Attention-Sink `PR` Collapse Detection** (*Plato's Imprint*), **Rescaled Ridge** (*ComfyUI-PlatoKeys*), **Platonic Hub Chaining** (`A -> Hub -> B`), and **RISE Representation Scale Verification** (`RsvVerdict`) in read-only `OPTBRDG1` adapters (zero base-weight mutation).
   - Plugs directly into `run_bridged_distributed_pipeline()` so small edge donors (e.g., an `aarch64` NEON worker at `dim=64`) can bridge dual-stream mHC states into larger desktop `x86-64` recipients (`dim=128`) over live TCP!
   - Full Dec 2026 primary-source audit (Qwen4-35B-A3B PLE, Inkling-2-Mini MoE, Gemma-4-E2B PLE, SophonticAI, J-Comm, Plato's Imprint): [docs/RESEARCH_AUDIT_QWEN4_PLATO_KEYS.md](docs/RESEARCH_AUDIT_QWEN4_PLATO_KEYS.md).
5. **Native MCP Server & Loopback HTTP Control Bridge ([`src/mcp.rs`](src/mcp.rs), [`src/http_api.rs`](src/http_api.rs)):**
   - `loopbridge mcp` speaks standard **Model Context Protocol (MCP) JSON-RPC 2.0** over stdio (9 tools) so **Antigravity (`agy`)** or any MCP client can probe silicon, plan heterogeneous clusters, calibrate/verify cross-model Plato's Key bridges, audit model latent-loop compatibility, probe live shard nodes, benchmark assembly kernels, gate `.optpatch` weight edits, and boot-test the Ring-0 OS in QEMU.
   - One-command setup: `loopbridge agy-register --apply` (or `agy mcp add loopbridge -- loopbridge mcp`).

---

## Quick Start

```bash
cd 08-looped-bridge-cluster

# 1. Boot & self-test the 14 KB zero-Linux x86-64 Ring-0 OS inside QEMU
cargo run -- boot-os
# Or drop into the interactive Ring-0 COM1 serial shell (live echo, Backspace, Ctrl-C, Ctrl-D):
cargo run -- boot-os --interactive

# 2. Build & verify x86-64 AVX2 (8.8 KB), AArch64 NEON (4.7 KB), and cross-arch sharding parity
make -C asm test

# 3. Inspect host silicon, 5-layer stack plan & heterogeneous cluster plan with generic 4 GiB ARM64 edge preset
cargo run -- probe
cargo run -- plan
cargo run -- cluster plan --include-edge-arm64
cargo run -- bench-asm

# 4. Run Cross-Model Latent Bridge calibration (including Position-0 sink collapse rescue & Hub chaining)
cargo run -- bridge demo --simulate-sink --test-chain
cargo run -- bridge architectures

# 5. Register loopbridge as a native MCP tool server for Antigravity CLI (`agy`)
cargo run -- agy-register --apply

# 6. Deploy & benchmark the 4.7 KB zero-libc AArch64 kernel on any USB-connected rooted ARM64 Android device
./targets/android-aarch64/deploy-adb.sh
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/RESEARCH_AUDIT_QWEN4_PLATO_KEYS.md](docs/RESEARCH_AUDIT_QWEN4_PLATO_KEYS.md), and [docs/ROADMAP.md](docs/ROADMAP.md).

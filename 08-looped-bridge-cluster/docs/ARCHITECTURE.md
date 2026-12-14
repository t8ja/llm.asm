# `loopbridge` (`08-looped-bridge-cluster`) Architecture

## Core Thesis: Low-Level Silicon Alignment + Cross-Model Bridging

Most modern AI stacks treat hardware as an opaque cloud VM: gigabytes of Python, PyTorch, libc, dynamic CUDA runtimes, and static model choices sit between the user's workload and physical silicon.

Complementing [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm)'s bare-metal UEFI GPU engine, **`loopbridge`** explores four low-level architectural extensions:
1. **Observe physical silicon continuously** via [`t8ja/sysopt`](https://github.com/t8ja/sysopt) (CPU SIMD, cache/memory bandwidth & pressure, GPU ISA & live VRAM occupancy).
2. **Select the strongest software/model stack dynamically** using online bleeding-edge intelligence (`loopbridge plan --live-online`), never hard-locking hardware to stale defaults, and verifying every candidate empirically on-device before adopting it.
3. **Run directly on bare metal / zero-libc ELF**—pairing ~8.8 KB x86-64 AVX2 and ~4.7 KB AArch64 NEON static assembly kernels (`asm/loop_kernel.S`, `asm/aarch64/loop_kernel_a64.S`) with looped-transformer depth dials (`K = 1/2/4`), hardware `PROT_READ` Restart-Test delta patches, and a 14 KB Ring-0 OS (`os/baremetal_os.S`).
4. **Bridge heterogeneous models and devices** via Plato's Key / Whitened Procrustes / RISE RSV (`src/bridge.rs`) over compact TCP pipeline-parallel activation hops (`src/cluster.rs`).

---

## Five-Layer Stack

### Layer 0 — Physical Silicon Interfaces
- **CPU:** `cpuid` + `xgetbv` detection of `AVX2 + FMA + F16C`, `AVX-512`, `VNNI`, plus baseline ARMv8.0-A NEON on AArch64.
- **GPU:** ISA classification in [`src/silicon.rs`](../src/silicon.rs) distinguishing NVIDIA Ampere (`sm_86`) and Ada (`sm_89`) targets (eligible for hand-assembled SASS kernels like `alesha-pro/llm.asm`), Blackwell (`sm_120` NVFP4), AMD RDNA/CDNA (ROCm/Vulkan), and Intel Arc.
- **Memory & Contention:** Live VRAM occupancy (`defer_when_gpu_busy_pct`, default 75%) and RAM pressure automatically throttle depth `K` or defer background inference.

### Layer 1 — Zero-libc Static Assembly Engines (`asm/loop_kernel.S`, `asm/aarch64/loop_kernel_a64.S`)
- Assembled with GNU `as` + `ld -static -z noexecstack --gc-sections -s` into **~8.8 KB (x86-64)** and **~4.7 KB (AArch64)** (`0` dynamic libraries, `0` libc, non-executable `GNU_STACK RW`).
- Uses raw Linux syscalls (`openat`, `lseek`, `mmap`, `madvise(MADV_HUGEPAGE)`, `clock_gettime`, `write`, `exit`).
- Pre-allocates a single cache-line-aligned contiguous scratchpad arena (`stream_a`, `stream_b`, `layer_out`, `q_act`, `kv_cache`) so decode performs **zero dynamic allocations**.
- Implements the `Q8_0` `INT8×INT8` inner dot product (`vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd` + `vfmadd231ss` on x86-64; `smull`/`smull2`/`sadalp`/`addv` on AArch64) with activation clamping to `[-127, 127]` to guarantee zero 16-bit saturation overflow.

### Layer 2 — Looped Transformer Depth Dial
Incorporates the late-2026 looped-transformer execution primitives (*NVIDIA Dory 1.0 4B*, *SenseNova-Loop-9B*, *Inkling 2 Mini*):
- **Shared Pinned Middle Block:** Re-executes layers `[n_in .. n_in + n_loop)` `K` times from the same memory region, maximizing L1/L2/L3 cache residency.
- **Last-Loop-Only KV Caching (Dory 1.0):** Register flag `pass == K - 1` gates KV cache writes so `K = 4` consumes the exact same KV memory as `K = 1`.
- **2-Stream mHC Residual Mixing (SenseNova-Loop-9B):** Optional doubly-stochastic 2×2 Sinkhorn mixing across dual residual streams (`apply_mhc_mix`) prevents recurrent representation collapse across passes.
- **Dynamic `K` Schedule:** `K=1` (reflex/contended GPU), `K=2` (interactive standard), `K=4` (deep audit/reasoning).

### Layer 3 — Restart-Test Self-Rewriting Gate (`arXiv:2611.21885`)
Implements the empirical safety separation highlighted in Fan et al. (*Language Models Can Rewrite Their Own Weights*, Nov 2026) and the **Restart Test**:
- **Hardware-Enforced Immutability:** Base weights (`.optloop`) are mapped strictly `PROT_READ | MAP_PRIVATE`.
- **External Delta Artifacts (`.optpatch` / `OPTPATC1`):** Candidate self-edits (`BIAS_ADD = 1`, `RANK1_DIR_SUB = 2`) are written to separate hashed files by [`write_optpatch_binary`](../src/inhabit.rs) and applied in registers at the target layer.
- **Promotion Gate ([`RestartTestGate::evaluate`](../src/inhabit.rs)):**
  - Enforces the `>= 27B` parameter scale floor (2B/4B/9B models fail or break themselves).
  - Requires `>= 20` paired-seed held-out tasks, net improvement (`candidate > base`), `0` regressions, `0` NaN/Inf events, and unchanged base SHA-256.
  - Only verified patches are promoted atomically; removing the patch restores bit-identical base behavior on restart.

### Layer 4 — Rust Orchestrator, Cross-Model Latent Bridges & MCP Control
- The entire Rust crate enforces `#![forbid(unsafe_code)]`, isolating low-level machine code cleanly across a process + immutable file boundary (`src/kernel_bridge.rs`).
- `src/bridge.rs` implements read-only `OPTBRDG1` cross-model adapters (Plato's Key Variance-Matched Procrustes, Plato's Imprint Spectrally Whitened Procrustes with Position-0 attention-sink detection, Rescaled Ridge, Platonic Hub chaining, and RISE RSV gating) used directly by `run_bridged_distributed_pipeline()`.
- `loopbridge plan --live-online` queries a configured OpenAI-compatible online LLM endpoint (API key via env var only, never stored in config) to refresh bleeding-edge model/runtime recommendations for the host's live silicon profile.

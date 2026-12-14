//! `loopbridge` (`llm.asm/08-looped-bridge-cluster`) — Looped-Transformer Assembly,
//! Cross-Model Latent Bridging & Heterogeneous Pipeline-Parallel Cluster Stack.
//!
//! Pairs live [`sysopt`] hardware telemetry and optional online model-matching with
//! zero-libc x86-64 AVX2/FMA + AArch64 NEON looped-transformer & Restart-Test assembly
//! kernels (`asm/loop_kernel.S`, `asm/aarch64/loop_kernel_a64.S`), a 14 KB Ring-0 OS,
//! Plato's Key cross-model latent bridging (`bridge`), heterogeneous TCP sharding
//! (`cluster`), and MCP tooling (`mcp`), keeping all Rust orchestration memory-safe.

#![forbid(unsafe_code)]

pub mod bridge;
pub mod cluster;
pub mod http_api;
pub mod inhabit;
pub mod kernel_bridge;
pub mod mcp;
pub mod silicon;

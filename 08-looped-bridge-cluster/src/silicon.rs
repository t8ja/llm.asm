//! Silicon capability assessment built on live `sysopt::SystemProfile` telemetry.
//!
//! Classifies CPU SIMD, GPU compute ISA (`sm_86`, `sm_89`, `sm_120`, AMD ROCm/Vulkan, Intel Arc),
//! live VRAM occupancy/contention, RAM pressure, looped-transformer `K`-depth schedules, and
//! zero-libc assembly kernel eligibility.

use serde::{Deserialize, Serialize};
use sysopt::{MemoryPressure, SimdTier, SystemProfile};

/// Local LLM capability tier derived from live `sysopt` hardware telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SiliconTier {
    /// Tight memory/no discrete compute GPU: deterministic checks + ASM micro-kernels + online escalation.
    CloudOnly,
    /// 4–10 GiB VRAM (or >=16 GiB RAM w/ AVX2): looped 4B–8B models (NVIDIA Dory 1.0 K=1/2/4) + hybrid online.
    LocalLight,
    /// 11–21 GiB VRAM (or >=60 GiB RAM w/ AVX2): looped 9B–26B (SenseNova-Loop-9B / Inkling 2 Mini) & 14B–20B models.
    LocalStandard,
    /// >=22 GiB VRAM: 27B–35B+ MoE/dense models at 64k+ context + safe >=27B Restart-Test weight delta edits.
    LocalWorkstation,
}

impl SiliconTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            SiliconTier::CloudOnly => "cloud-only",
            SiliconTier::LocalLight => "local-light",
            SiliconTier::LocalStandard => "local-standard",
            SiliconTier::LocalWorkstation => "local-workstation",
        }
    }

    pub fn supports_local_llm(&self) -> bool {
        *self >= SiliconTier::LocalLight
    }
}

/// Detected GPU compute ISA for low-level kernel inhabitation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuIsaProfile {
    NvidiaAmpereSm86,
    NvidiaAdaSm89,
    NvidiaBlackwellSm120,
    NvidiaOther,
    AmdRocmVulkan,
    IntelArcVulkan,
    CpuOnly,
}

impl GpuIsaProfile {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuIsaProfile::NvidiaAmpereSm86 => "nvidia-sm86-ampere",
            GpuIsaProfile::NvidiaAdaSm89 => "nvidia-sm89-ada",
            GpuIsaProfile::NvidiaBlackwellSm120 => "nvidia-sm120-blackwell",
            GpuIsaProfile::NvidiaOther => "nvidia-cuda",
            GpuIsaProfile::AmdRocmVulkan => "amd-rocm-vulkan",
            GpuIsaProfile::IntelArcVulkan => "intel-arc-vulkan",
            GpuIsaProfile::CpuOnly => "cpu-only",
        }
    }

    pub fn detect(gpu_name: Option<&str>) -> Self {
        let Some(raw) = gpu_name else {
            return GpuIsaProfile::CpuOnly;
        };
        let lower = raw.to_ascii_lowercase();
        if lower.contains("rtx 50") || lower.contains("b200") || lower.contains("gb200") {
            GpuIsaProfile::NvidiaBlackwellSm120
        } else if lower.contains("rtx 40")
            || lower.contains("l40")
            || lower.contains("ada")
            || lower.contains("rtx 6000 ada")
        {
            GpuIsaProfile::NvidiaAdaSm89
        } else if lower.contains("rtx 30")
            || lower.contains("a100")
            || lower.contains("a6000")
            || lower.contains("a40")
            || lower.contains("ampere")
        {
            GpuIsaProfile::NvidiaAmpereSm86
        } else if lower.contains("nvidia")
            || lower.contains("geforce")
            || lower.contains("quadro")
            || lower.contains("rtx")
        {
            GpuIsaProfile::NvidiaOther
        } else if lower.contains("radeon") || lower.contains("amd") || lower.contains("instinct") {
            GpuIsaProfile::AmdRocmVulkan
        } else if lower.contains("arc") || lower.contains("intel") {
            GpuIsaProfile::IntelArcVulkan
        } else {
            GpuIsaProfile::CpuOnly
        }
    }

    /// True if GPU matches an existing hand-assembled SASS target (`sm_86`/`sm_89`).
    pub fn supports_baremetal_sass(&self) -> bool {
        matches!(
            self,
            GpuIsaProfile::NvidiaAmpereSm86 | GpuIsaProfile::NvidiaAdaSm89
        )
    }
}

/// Runtime depth-scaling dial for Looped Transformers (NVIDIA Dory 1.0 / SenseNova-Loop-9B / Inkling 2 Mini).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopedDepthSchedule {
    pub reflex_k: u32,
    pub standard_k: u32,
    pub deep_audit_k: u32,
    pub last_loop_kv_only: bool,
    pub self_rewriting_scale_safe: bool,
}

/// Complete silicon assessment extending `sysopt::SystemProfile`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SiliconAssessment {
    pub tier: SiliconTier,
    pub best_gpu_name: Option<String>,
    pub gpu_isa: GpuIsaProfile,
    pub vram_total_mib: u64,
    pub vram_free_mib: u64,
    pub vram_occupancy_pct: f32,
    pub vram_contended: bool,
    pub ram_total_gib: f64,
    pub ram_avail_gib: f64,
    pub simd_tier: SimdTier,
    pub asm_kernel_eligible: bool,
    pub looped_schedule: LoopedDepthSchedule,
    pub recommended_runtime: String,
    pub recommended_context_tokens: usize,
    pub recommended_quant: String,
    pub recommended_local_models: Vec<String>,
    /// Verified clean-dense models (no sparse MoE router jitter, no discrete-token PLE lookup
    /// table) suitable for continuous latent loops (COCONUT/Sophontic-style) or donor bridging.
    pub recommended_clean_dense_latent_targets: Vec<String>,
    pub online_escalation_recommended: bool,
    pub rationale: Vec<String>,
}

impl SiliconAssessment {
    pub fn assess(profile: &SystemProfile, max_gpu_occupancy_pct: f32) -> Self {
        let mut rationale = Vec::new();
        let ram_total_gib = profile.memory.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let ram_avail_gib = profile.memory.available_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

        let best_gpu = profile
            .gpu
            .devices
            .iter()
            .max_by_key(|d| d.vram_total_mib.unwrap_or(0));

        let (best_gpu_name, vram_total_mib, vram_free_mib, vram_occupancy_pct) = match best_gpu {
            Some(dev) => (
                Some(dev.name.clone()),
                dev.vram_total_mib.unwrap_or(0),
                dev.vram_free_mib.unwrap_or(0),
                dev.occupancy_pct.unwrap_or(0.0),
            ),
            None => (None, 0, 0, 0.0),
        };

        let gpu_isa = GpuIsaProfile::detect(best_gpu_name.as_deref());
        let vram_contended = vram_total_mib > 0 && vram_occupancy_pct >= max_gpu_occupancy_pct;
        let has_fast_simd = profile.cpu.simd_tier >= SimdTier::Avx2;
        let asm_kernel_eligible = has_fast_simd || gpu_isa.supports_baremetal_sass();

        let tier = if vram_total_mib >= 22_000 {
            rationale.push(format!(
                "GPU `{}` ({}) has {:.1} GiB VRAM — capable of Qwen4-35B-A3B (57B on disk w/ 20.5B NVMe/RAM PLE offload) & >=27B clean dense models (Qwen3.8-27B / Gemma-4-31B) for safe Restart-Test weight deltas",
                best_gpu_name.as_deref().unwrap_or("GPU"),
                gpu_isa.as_str(),
                vram_total_mib as f64 / 1024.0
            ));
            SiliconTier::LocalWorkstation
        } else if vram_total_mib >= 11_000 {
            rationale.push(format!(
                "GPU `{}` ({}) has {:.1} GiB VRAM — ideal for looped models (SenseNova-Loop-9B / Inkling 2 Mini 26.4B-A3.4B MoE) or Qwen4-35B-A3B GSQ-RCO/LookAtMyQuant (14.7 GiB RAM + NVMe PLE stream)",
                best_gpu_name.as_deref().unwrap_or("GPU"),
                gpu_isa.as_str(),
                vram_total_mib as f64 / 1024.0
            ));
            SiliconTier::LocalStandard
        } else if vram_total_mib >= 4_000 {
            rationale.push(format!(
                "GPU `{}` ({}) has {:.1} GiB VRAM — looped 4B–8B models (NVIDIA Dory 1.0 4B K=1/2/4) or clean-dense donor models (Qwen3.5-4B / Ministral-3-3B) bridged via Plato's Key",
                best_gpu_name.as_deref().unwrap_or("GPU"),
                gpu_isa.as_str(),
                vram_total_mib as f64 / 1024.0
            ));
            SiliconTier::LocalLight
        } else if ram_total_gib >= 60.0 && has_fast_simd {
            rationale.push(format!(
                "High-RAM host ({:.1} GiB RAM, SIMD: {}) — capable of CPU/MoE (Qwen4-35B-A3B RAM-pinned PLE) & looped local models via AVX2 ASM kernels or llama-server",
                ram_total_gib, profile.cpu.simd_tier
            ));
            SiliconTier::LocalStandard
        } else if ram_total_gib >= 15.5 && has_fast_simd {
            rationale.push(format!(
                "CPU-only host ({:.1} GiB RAM, SIMD: {}) — supports looped 4B (Dory K=1..4), clean-dense 3B–4B donors, or Qwen4-35B-A3B LookAtMyQuant flash-split",
                ram_total_gib, profile.cpu.simd_tier
            ));
            SiliconTier::LocalLight
        } else {
            rationale.push(format!(
                "Limited local LLM headroom ({:.1} GiB RAM, {} MiB VRAM) — use zero-libc AVX2/NEON micro-kernels, heterogeneous Plato's Key / pipeline cluster sharding, or online bleeding-edge API",
                ram_total_gib, vram_total_mib
            ));
            SiliconTier::CloudOnly
        };

        if gpu_isa.supports_baremetal_sass() {
            rationale.push(format!(
                "Silicon `{}` matches zero-libc SM86/SM89 SASS target (llm.asm-class static GPU execution eligible)",
                gpu_isa.as_str()
            ));
        }
        if vram_contended {
            rationale.push(format!(
                "Live VRAM contention ({:.1}% used, {} MiB free) — throttling loop depth & deferring background local inference",
                vram_occupancy_pct, vram_free_mib
            ));
        }
        if matches!(
            profile.memory.pressure,
            MemoryPressure::High | MemoryPressure::Critical
        ) {
            rationale.push(format!(
                "Host memory pressure is {} ({:.2} GiB avail) — defer heavy local model loads",
                profile.memory.pressure, ram_avail_gib
            ));
        }

        let looped_schedule = match tier {
            SiliconTier::LocalWorkstation => LoopedDepthSchedule {
                reflex_k: 1,
                standard_k: 2,
                deep_audit_k: if vram_contended { 2 } else { 4 },
                last_loop_kv_only: true,
                self_rewriting_scale_safe: true,
            },
            SiliconTier::LocalStandard | SiliconTier::LocalLight => LoopedDepthSchedule {
                reflex_k: 1,
                standard_k: 2,
                deep_audit_k: if vram_contended { 1 } else { 4 },
                last_loop_kv_only: true,
                self_rewriting_scale_safe: false,
            },
            SiliconTier::CloudOnly => LoopedDepthSchedule {
                reflex_k: 1,
                standard_k: 1,
                deep_audit_k: 2,
                last_loop_kv_only: true,
                self_rewriting_scale_safe: false,
            },
        };

        let (
            recommended_runtime,
            recommended_context_tokens,
            recommended_quant,
            recommended_local_models,
            recommended_clean_dense_latent_targets,
            online_escalation_recommended,
        ) = match tier {
            SiliconTier::LocalWorkstation => (
                if gpu_isa.supports_baremetal_sass() {
                    "Static SM86/SM89 SASS engine (llm.asm-class) OR llama-server / vLLM (with NVMe/RAM PLE offload)"
                        .to_string()
                } else {
                    "llama-server / vLLM (with NVMe/RAM PLE offload)".to_string()
                },
                65_536,
                "GSQ-RCO / LookAtMyQuant-14.7GB / Q4_K_M".to_string(),
                vec![
                    "Qwen/Qwen4-35B-A3B (35B MoE / ~3.8B active + 20.5B NVMe/RAM PLE, 1M ctx; use `none` on vLLM or `off` on HF card; Swift-Qwen4 reduces CoT)".into(),
                    "Qwen/Qwen3.8-27B (dense 27B, no MoE/PLE; minimum verified scale for safe Restart-Test weight deltas)".into(),
                    "google/gemma-4-31B-it (dense 31B, no PLE; clean residual stream)".into(),
                ],
                vec![
                    "Qwen/Qwen3.8-27B (dense 27B, Apache 2.0)".into(),
                    "google/gemma-4-31B-it (dense 31B, Apache 2.0)".into(),
                ],
                false,
            ),
            SiliconTier::LocalStandard => (
                "llama-server / vLLM (looped transformer + NVMe PLE offload)".to_string(),
                32_768,
                "GSQ-RCO IQ3_XXS / LookAtMyQuant-14.7GB / Q4_K_M".to_string(),
                vec![
                    "Qwen/Qwen4-35B-A3B GSQ-RCO or LookAtMyQuant-14.7GB (NVMe/RAM PLE offload, ~15 GiB RAM/VRAM)".into(),
                    "thinkingmachines/Inkling-2-Mini (26.4B total / 3.4B active sparse MoE, middle 12 layers looped 3x)".into(),
                    "SenseNova-Loop-9B (32->56 looped + 2-stream mHC, ~12-15 GiB VRAM)".into(),
                ],
                vec![
                    "Qwen/Qwen3.5-4B (clean dense 4B, no MoE/PLE)".into(),
                    "mistralai/Ministral-3-3B-Reasoning-2512 (clean dense 3.4B, no MoE/PLE)".into(),
                ],
                false,
            ),
            SiliconTier::LocalLight => (
                "llama-server (looped Dory K=1/2/4) + Plato's Key cross-model donor bridge".to_string(),
                16_384,
                "NVFP4 / Q4_K_M / LookAtMyQuant-3.5GB-flash".to_string(),
                vec![
                    "NVIDIA Dory 1.0 4B (looped 8+20xK+8, K=1/2/4 dial, 9B-class SWE-bench in 4B VRAM)".into(),
                    "Qwen/Qwen3.5-4B or mistralai/Ministral-3-3B-Reasoning-2512 (clean dense 3B-4B)".into(),
                    "Qwen/Qwen4-35B-A3B LookAtMyQuant 3.5GB-peak-RAM + NVMe flash split (if fast NVMe)".into(),
                ],
                vec![
                    "Qwen/Qwen3.5-4B (clean dense 4B, no MoE/PLE)".into(),
                    "mistralai/Ministral-3-3B-Reasoning-2512 (clean dense 3.4B, no MoE/PLE)".into(),
                ],
                true,
            ),
            SiliconTier::CloudOnly => (
                "Zero-libc AVX2/NEON ASM micro-kernels (`loopbridge-asm`) + Plato's Key edge donor bridge + online API"
                    .to_string(),
                0,
                "Q8_0 (micro-kernel)".to_string(),
                Vec::new(),
                vec![
                    "Small dense donor (0.5B-1.5B, e.g. Qwen2.5-0.5B/1.5B) bridged via Whitened Procrustes (`OPTBRDG1`) into a larger recipient".into(),
                ],
                true,
            ),
        };

        Self {
            tier,
            best_gpu_name,
            gpu_isa,
            vram_total_mib,
            vram_free_mib,
            vram_occupancy_pct,
            vram_contended,
            ram_total_gib,
            ram_avail_gib,
            simd_tier: profile.cpu.simd_tier,
            asm_kernel_eligible,
            looped_schedule,
            recommended_runtime,
            recommended_context_tokens,
            recommended_quant,
            recommended_local_models,
            recommended_clean_dense_latent_targets,
            online_escalation_recommended,
            rationale,
        }
    }

    pub fn should_defer_local_inference(&self, profile: &SystemProfile) -> bool {
        self.vram_contended
            || matches!(
                profile.memory.pressure,
                MemoryPressure::High | MemoryPressure::Critical
            )
    }

    pub fn render_online_bleeding_edge_prompt(&self) -> String {
        format!(
            "Assess the current bleeding-edge open-weight local LLMs (dense, sparse MoE with NVMe/RAM PLE offloading like Qwen4-35B-A3B, and looped/recurrent-depth transformers in GGUF/GSQ-RCO/LookAtMyQuant/NVFP4/AWQ for llama.cpp, vLLM, Ollama, or zero-libc ASM/SASS engines like llm.asm) best suited to inhabit this exact physical hardware:\n\
             - GPU: {} (ISA: {}, {} MiB total VRAM, {} MiB currently free)\n\
             - RAM: {:.1} GiB total ({:.1} GiB available)\n\
             - CPU SIMD: {} (zero-libc AVX2/NEON/SASS kernel eligible: {})\n\
             Return the top 3 open-weight models with: exact quantization & NVMe PLE offload footprint, whether the model is clean-dense (eligible for continuous latent loops / Restart-Test delta edits >=27B per arXiv:2611.21885) vs MoE/PLE (best used frozen or bridged via Plato's Key / Whitened Procrustes / J-Comm), looped-transformer K depth & last-loop KV support, max safe context window, and a reproducible local benchmark command to verify on-device before adopting.",
            self.best_gpu_name.as_deref().unwrap_or("None (CPU-only)"),
            self.gpu_isa.as_str(),
            self.vram_total_mib,
            self.vram_free_mib,
            self.ram_total_gib,
            self.ram_avail_gib,
            self.simd_tier,
            self.asm_kernel_eligible,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use sysopt::{GpuDevice, GpuProfile};

    fn base_profile() -> SystemProfile {
        SystemProfile::detect(Path::new("."), Path::new("."))
    }

    #[test]
    fn test_workstation_ada_and_contention_throttling() {
        let mut p = base_profile();
        p.gpu = GpuProfile::from_devices(vec![GpuDevice {
            vendor: "NVIDIA".into(),
            name: "RTX 4090".into(),
            vram_total_mib: Some(24_576),
            vram_used_mib: Some(2_000),
            vram_free_mib: Some(22_576),
            utilization_pct: Some(5),
            occupancy_pct: Some(8.1),
        }]);
        let a = SiliconAssessment::assess(&p, 75.0);
        assert_eq!(a.tier, SiliconTier::LocalWorkstation);
        assert_eq!(a.gpu_isa, GpuIsaProfile::NvidiaAdaSm89);
        assert!(a.gpu_isa.supports_baremetal_sass());
        assert!(a.looped_schedule.self_rewriting_scale_safe);
        assert_eq!(a.looped_schedule.deep_audit_k, 4);

        p.gpu.devices[0].occupancy_pct = Some(92.0);
        let busy = SiliconAssessment::assess(&p, 75.0);
        assert!(busy.vram_contended);
        assert_eq!(busy.looped_schedule.deep_audit_k, 2);
        assert!(busy.should_defer_local_inference(&p));
    }

    #[test]
    fn test_tight_vram_prefers_looped_dory() {
        let mut p = base_profile();
        p.gpu = GpuProfile::from_devices(vec![GpuDevice {
            vendor: "NVIDIA".into(),
            name: "RTX 3060 Laptop GPU".into(),
            vram_total_mib: Some(6_144),
            vram_used_mib: Some(400),
            vram_free_mib: Some(5_744),
            utilization_pct: Some(3),
            occupancy_pct: Some(6.5),
        }]);
        let a = SiliconAssessment::assess(&p, 75.0);
        assert_eq!(a.tier, SiliconTier::LocalLight);
        assert_eq!(a.gpu_isa, GpuIsaProfile::NvidiaAmpereSm86);
        assert!(a
            .recommended_local_models
            .iter()
            .any(|m| m.contains("Dory")));
        assert!(!a.looped_schedule.self_rewriting_scale_safe);
    }
}

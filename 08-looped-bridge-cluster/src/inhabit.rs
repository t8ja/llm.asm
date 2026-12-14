//! Optimal Hardware-to-Runtime Planner & Restart-Test Weight Delta Gate.
//!
//! 1. Synthesizes a 5-layer hardware-to-software stack plan (`InhabitationPlan`),
//!    optionally querying an online bleeding-edge LLM resource and caching the result.
//! 2. Enforces the Fan et al. (`arXiv:2611.21885`) + `@KuxAI.7x` Restart-Test safety gate
//!    (`>= 27B` scale floor, immutable `PROT_READ` base weights, paired-seed held-out eval,
//!    zero regressions) and serializes binary `.optpatch` (`OPTPATC1`) overlays consumed
//!    directly by `asm/loopbridge-asm`.

use crate::silicon::SiliconAssessment;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Minimum model parameter scale (billions) where gradient-free self-rewriting (arXiv:2611.21885)
/// was observed to improve rather than corrupt itself.
pub const MIN_SAFE_SELF_REWRITE_BILLIONS: f32 = 27.0;

/// Online endpoint settings for live bleeding-edge hardware-to-software lookups.
/// Never stores raw API keys — references an environment variable name only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineAdvisorConfig {
    pub endpoint: String,
    pub model: String,
    pub api_key_env: String,
}

impl OnlineAdvisorConfig {
    /// Resolve from environment variables (`LOOPBRIDGE_ONLINE_ENDPOINT`, `LOOPBRIDGE_ONLINE_MODEL`,
    /// `LOOPBRIDGE_API_KEY_ENV` defaulting to `OPENROUTER_API_KEY`).
    pub fn from_env() -> Option<Self> {
        let endpoint = std::env::var("LOOPBRIDGE_ONLINE_ENDPOINT").ok()?;
        if endpoint.trim().is_empty() {
            return None;
        }
        let model = std::env::var("LOOPBRIDGE_ONLINE_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "anthropic/claude-sonnet-4".to_string());
        let api_key_env = std::env::var("LOOPBRIDGE_API_KEY_ENV")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "OPENROUTER_API_KEY".to_string());
        Some(Self {
            endpoint,
            model,
            api_key_env,
        })
    }
}

/// Supported delta patch edits executed inside `asm/loop_kernel.S`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WeightEditKind {
    /// Adds `alpha * vec[D]` to target layer output (arXiv:2611.21885 Session 8 bias edit).
    BiasAdd = 1,
    /// Removes `alpha * dot(y, dir) * dir` from target layer output (arXiv:2611.21885 Sec 3.3).
    Rank1DirSub = 2,
}

/// Auditable metadata for a Restart-Test delta patch (`.optpatch`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeltaPatchDescriptor {
    pub patch_id: String,
    pub base_model_name: String,
    pub base_model_sha256: String,
    pub model_params_billions: f32,
    pub target_layer: u32,
    pub edit_kind: WeightEditKind,
    pub alpha: f32,
    pub dim: u32,
}

/// Outcome of a fixed paired-seed held-out evaluation comparing unedited base vs. shadow patch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedEvalOutcome {
    pub paired_tasks: u32,
    pub base_score_pct: f32,
    pub candidate_score_pct: f32,
    pub regressions: u32,
    pub nan_or_inf_detected: bool,
    pub base_sha256_after_eval: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "kebab-case")]
pub enum RestartTestVerdict {
    Promote { reason: String },
    Withdraw { reasons: Vec<String> },
}

pub struct RestartTestGate;

impl RestartTestGate {
    pub fn evaluate(
        patch: &DeltaPatchDescriptor,
        eval: &PairedEvalOutcome,
        allow_experimental_small_scale: bool,
    ) -> RestartTestVerdict {
        let mut reasons = Vec::new();

        if !allow_experimental_small_scale
            && patch.model_params_billions < MIN_SAFE_SELF_REWRITE_BILLIONS
        {
            reasons.push(format!(
                "Model scale {:.1}B is below the {:.0}B self-rewriting safety floor (arXiv:2611.21885 showed 2B–9B models fail or corrupt themselves)",
                patch.model_params_billions, MIN_SAFE_SELF_REWRITE_BILLIONS
            ));
        }

        if eval.base_sha256_after_eval != patch.base_model_sha256 {
            reasons.push(
                "Base model SHA-256 changed during evaluation — immutable PROT_READ weight invariant violated"
                    .to_string(),
            );
        }

        if eval.nan_or_inf_detected {
            reasons.push("NaN/Inf numerical instability detected in candidate forward pass".into());
        }

        if eval.paired_tasks < 20 {
            reasons.push(format!(
                "Insufficient paired held-out evaluation tasks ({} < 20 minimum)",
                eval.paired_tasks
            ));
        }

        if eval.regressions > 0 {
            reasons.push(format!(
                "Candidate introduced {} paired-seed regression(s) on held-out tasks",
                eval.regressions
            ));
        }

        let delta = eval.candidate_score_pct - eval.base_score_pct;
        if delta <= 0.0 {
            reasons.push(format!(
                "No net improvement on held-out suite ({:.2}% vs base {:.2}%)",
                eval.candidate_score_pct, eval.base_score_pct
            ));
        }

        if reasons.is_empty() {
            RestartTestVerdict::Promote {
                reason: format!(
                    "Verified +{:.2} pts over base across {} paired tasks (0 regressions, base SHA-256 immutable)",
                    delta, eval.paired_tasks
                ),
            }
        } else {
            RestartTestVerdict::Withdraw { reasons }
        }
    }
}

/// Serialize a binary `.optpatch` (`OPTPATC1`) consumable directly by `asm/loopbridge-asm`.
pub fn write_optpatch_binary(
    desc: &DeltaPatchDescriptor,
    vec: &[f32],
    out_path: &Path,
) -> Result<()> {
    if vec.len() != desc.dim as usize {
        bail!(
            "patch vector length {} does not match descriptor dim {}",
            vec.len(),
            desc.dim
        );
    }
    if desc.dim == 0 || !desc.dim.is_multiple_of(32) {
        bail!("patch dim {} must be a positive multiple of 32", desc.dim);
    }
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut bytes = Vec::with_capacity(32 + vec.len() * 4);
    bytes.extend_from_slice(b"OPTPATC1");
    bytes.extend_from_slice(&desc.target_layer.to_le_bytes());
    bytes.extend_from_slice(&(desc.edit_kind as u32).to_le_bytes());
    bytes.extend_from_slice(&desc.alpha.to_le_bytes());
    bytes.extend_from_slice(&desc.dim.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    for &v in vec {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(out_path, bytes)
        .with_context(|| format!("failed writing binary patch {}", out_path.display()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InhabitationPlan {
    pub assessment: SiliconAssessment,
    pub execution_stack: Vec<String>,
    pub online_bleeding_edge_advice: Option<String>,
    pub cache_path: Option<String>,
}

impl InhabitationPlan {
    pub fn cache_file_path() -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return Some(PathBuf::from(xdg).join("loopbridge/bleeding-edge-plan.json"));
            }
        }
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".cache/loopbridge/bleeding-edge-plan.json"))
    }

    pub fn build(assessment: SiliconAssessment, online_advice: Option<String>) -> Self {
        let stack = vec![
            format!(
                "Layer 0 (Silicon): GPU ISA=`{}`, CPU SIMD=`{}`, zero-libc ASM eligible={}",
                assessment.gpu_isa.as_str(),
                assessment.simd_tier,
                assessment.asm_kernel_eligible
            ),
            format!(
                "Layer 1 (Kernel): {} | 2 MiB THP PROT_READ weights + contiguous scratchpad",
                if assessment.gpu_isa.supports_baremetal_sass() {
                    "SM86/SM89 static SASS (`llm.asm`-class) + AVX2 Q8_0 (`asm/loopbridge-asm`)"
                } else if assessment.asm_kernel_eligible {
                    "AVX2+FMA Q8_0 INT8xINT8 (`asm/loopbridge-asm`) + llama-server"
                } else {
                    "Deterministic checks + remote OpenAI-compatible inference"
                }
            ),
            format!(
                "Layer 2 (Depth Dial): Looped K={} (reflex) / K={} (standard) / K={} (deep audit), last-loop-only KV={}",
                assessment.looped_schedule.reflex_k,
                assessment.looped_schedule.standard_k,
                assessment.looped_schedule.deep_audit_k,
                assessment.looped_schedule.last_loop_kv_only,
            ),
            format!(
                "Layer 3 (Weights & Restart Test): Immutable PROT_READ base + `.optpatch` overlay (self-rewriting safe on host={})",
                assessment.looped_schedule.self_rewriting_scale_safe
            ),
            format!(
                "Layer 4 (Software Stack): {} | models: {}",
                assessment.recommended_runtime,
                if assessment.recommended_local_models.is_empty() {
                    "online bleeding-edge API fallback".to_string()
                } else {
                    assessment.recommended_local_models.join(" ; ")
                }
            ),
        ];

        Self {
            assessment,
            execution_stack: stack,
            online_bleeding_edge_advice: online_advice,
            cache_path: Self::cache_file_path().map(|p| p.display().to_string()),
        }
    }

    pub fn query_online_bleeding_edge(
        cfg: &OnlineAdvisorConfig,
        assessment: &SiliconAssessment,
    ) -> Result<String> {
        let api_key = std::env::var(&cfg.api_key_env).with_context(|| {
            format!(
                "environment variable `{}` is not set for online bleeding-edge query",
                cfg.api_key_env
            )
        })?;
        let url = format!("{}/chat/completions", cfg.endpoint.trim_end_matches('/'));
        let payload = serde_json::json!({
            "model": cfg.model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert low-level systems & local AI silicon-inhabitation advisor. Be concise, empirical, and distinguish verified benchmarks from vendor claims."
                },
                {
                    "role": "user",
                    "content": assessment.render_online_bleeding_edge_prompt()
                }
            ]
        });

        let out = Command::new("curl")
            .args([
                "-fsS",
                "--max-time",
                "45",
                "-H",
                "Content-Type: application/json",
                "-H",
                &format!("Authorization: Bearer {api_key}"),
                "-d",
                &payload.to_string(),
                &url,
            ])
            .output()
            .context("failed to spawn `curl` for online bleeding-edge query")?;

        if !out.status.success() {
            bail!(
                "online bleeding-edge query failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }

        let parsed: serde_json::Value = serde_json::from_slice(&out.stdout)
            .context("invalid JSON from online bleeding-edge endpoint")?;
        let advice = parsed["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("(empty response)")
            .to_string();

        if let Some(cache_p) = Self::cache_file_path() {
            if let Some(parent) = cache_p.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(
                &cache_p,
                serde_json::to_string_pretty(&serde_json::json!({
                    "silicon_tier": assessment.tier.as_str(),
                    "gpu_isa": assessment.gpu_isa.as_str(),
                    "vram_total_mib": assessment.vram_total_mib,
                    "advice": advice,
                }))
                .unwrap_or_default(),
            );
        }

        Ok(advice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_patch(params_b: f32) -> DeltaPatchDescriptor {
        DeltaPatchDescriptor {
            patch_id: "session-08-dir".into(),
            base_model_name: "Qwen3.5-27B".into(),
            base_model_sha256: "deadbeef".into(),
            model_params_billions: params_b,
            target_layer: 8,
            edit_kind: WeightEditKind::Rank1DirSub,
            alpha: 0.25,
            dim: 64,
        }
    }

    #[test]
    fn test_restart_test_gate_rules() {
        let good = PairedEvalOutcome {
            paired_tasks: 120,
            base_score_pct: 57.2,
            candidate_score_pct: 63.8,
            regressions: 0,
            nan_or_inf_detected: false,
            base_sha256_after_eval: "deadbeef".into(),
        };
        assert!(matches!(
            RestartTestGate::evaluate(&sample_patch(9.0), &good, false),
            RestartTestVerdict::Withdraw { .. }
        ));
        assert!(matches!(
            RestartTestGate::evaluate(&sample_patch(27.0), &good, false),
            RestartTestVerdict::Promote { .. }
        ));
        let tampered = PairedEvalOutcome {
            base_sha256_after_eval: "corrupted".into(),
            ..good
        };
        assert!(matches!(
            RestartTestGate::evaluate(&sample_patch(27.0), &tampered, false),
            RestartTestVerdict::Withdraw { .. }
        ));
    }

    #[test]
    fn test_write_optpatch_binary_format() {
        let p =
            std::env::temp_dir().join(format!("loopbridge_patch_{}.optpatch", std::process::id()));
        write_optpatch_binary(&sample_patch(27.0), &vec![0.1f32; 64], &p).unwrap();
        let raw = fs::read(&p).unwrap();
        assert_eq!(&raw[0..8], b"OPTPATC1");
        assert_eq!(raw.len(), 32 + 64 * 4);
        let _ = fs::remove_file(&p);
    }
}

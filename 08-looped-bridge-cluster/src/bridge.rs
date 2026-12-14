//! Cross-Model Latent Bridging Engine ("Plato's Key" + Whitened Procrustes + Rescaled Ridge).
//!
//! Pure-Rust (`#![forbid(unsafe_code)]`, zero external linear-algebra crates) implementation of
//! verified late-2026 closed-form cross-model representation alignment:
//!
//! 1. **Streaming Float64 [`SufficientStats`]** (*ComfyUI-PlatoKeys*): accumulates
//!    `(W, sum_x, sum_y, X^T X, X^T Y, Y^T Y)` plus per-dimension target `[min, max]` bounds in
//!    constant memory `O((d_x + d_y)^2)` and supports zero-cost reverse fitting via `.swap()`.
//! 2. **Variance-Matched Semi-Orthogonal Procrustes** (*Plato's Key*, Cheng et al., Hazy Research,
//!    Nov 2026): thin SVD on centered cross-covariance `M_xy = U Sigma V^T`, `R = U V^T`, and
//!    variance-matching scale `s = sqrt(tr(M_yy) / tr(U^T M_xx U))` (preserving recipient spread,
//!    which Hazy Research Fig. 2b showed outperforms least-squares scale shrinkage on 13/20 pairs).
//! 3. **Spectrally Whitened Procrustes & Position-0 Attention-Sink Collapse Detection**
//!    (*Plato's Imprint*, Vernij, Divergent Labs, Nov 2026): computes Participation Ratio
//!    `PR = (sum lambda_i)^2 / sum lambda_i^2` and linear CKA; detects no-BOS Position-0 sink
//!    collapse (`PR < 5.0`) and gently spheres + re-colors spectra via
//!    `M = s V_A (Lambda_A + gamma_A I)^(-alpha/2) R (Lambda_B + gamma_B I)^(+alpha/2) V_B^T`.
//! 4. **Rescaled Closed-Form Ridge Regression** (*ComfyUI-PlatoKeys* + *Plato's Key* Fig. 2b):
//!    solves `(M_xx + lambda I) W^T = M_xy` via Cholesky and rescales to match target variance,
//!    preserving anisotropic channel standard deviations (`ChStdR`).
//! 5. **Platonic Hub Analytical Composition** (`A -> Hub -> B` collapsed to one affine map) and
//!    **RISE Representation Scale Verification (RSV)** (*TACL 2026*): gates projected states
//!    against calibrated per-dimension recipient `[min, max]` bounds at inference time.
//! 6. **Restart-Test Safe Wire Format (`OPTBRIDGE1`)**: read-only activation adapter — never
//!    mutates base model weights.

use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const OPTBRIDGE_MAGIC: &[u8; 8] = b"OPTBRDG1";
const EPS: f64 = 1e-12;

/// Closed-form solver strategy for cross-model latent bridging.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum BridgeMethod {
    /// Exact Hazy Research Plato's Key: semi-orthogonal `R = U V^T` + variance-matching scale `s`.
    ProcrustesVariance,
    /// Divergent Labs Plato's Imprint: spectrally whitened Procrustes rescuing sink/outlier axes.
    WhitenedProcrustes {
        /// Whitening exponent in `[0.0, 1.0]` (`0.0` reduces to `ProcrustesVariance`; `0.5` typical).
        alpha: f64,
        /// Scale-invariant spectral damping fraction (`gamma * mean(lambda)`).
        gamma: f64,
    },
    /// Scale-invariant closed-form Ridge with variance rescaling (anisotropic / cross-encoder friendly).
    RescaledRidge {
        /// Relative regularization strength (`lambda = alpha * tr(M_xx) / d_x`).
        alpha: f64,
    },
    /// Low-rank PCA-subspace Procrustes (Hazy Research 256-PC compression finding).
    PcaProcrustes { rank: usize },
}

/// Geometric health diagnostics on paired calibration clouds (detects Position-0 attention sinks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometryDiagnostics {
    pub source_participation_ratio: f64,
    pub target_participation_ratio: f64,
    pub linear_cka: f64,
    pub source_sink_collapse_risk: bool,
    pub target_sink_collapse_risk: bool,
    pub recommendation: String,
}

/// Evaluation metrics on held-out paired activation clouds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeEvalMetrics {
    pub token_cosine: f64,
    pub centered_cosine: f64,
    pub rel_l2: f64,
    pub r2: f64,
    pub norm_ratio: f64,
    pub channel_std_corr: f64,
    pub rsv_pass_rate: f64,
}

/// Per-inference RISE Representation Scale Verification (TACL 2026 §4.3) verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RsvVerdict {
    pub passed: bool,
    pub out_of_range_dims: usize,
    pub max_overshoot_ratio: f64,
}

/// Centered first- and second-order statistics extracted from [`SufficientStats`].
#[derive(Debug, Clone)]
pub struct CenteredStats {
    pub mu_x: Vec<f64>,
    pub mu_y: Vec<f64>,
    pub m_xx: Vec<f64>,
    pub m_xy: Vec<f64>,
    pub m_yy: Vec<f64>,
}

/// Streaming float64 second-order sufficient statistics for paired hidden states `(X, Y)`.
#[derive(Debug, Clone)]
pub struct SufficientStats {
    pub d_x: usize,
    pub d_y: usize,
    pub weight_sum: f64,
    pub token_count: usize,
    sum_x: Vec<f64>,
    sum_y: Vec<f64>,
    sum_xx: Vec<f64>, // row-major [d_x * d_x]
    sum_xy: Vec<f64>, // row-major [d_x * d_y]
    sum_yy: Vec<f64>, // row-major [d_y * d_y]
    min_y: Vec<f64>,
    max_y: Vec<f64>,
}

impl SufficientStats {
    pub fn new(d_x: usize, d_y: usize) -> Result<Self> {
        ensure!(d_x > 0 && d_y > 0, "bridge dimensions must be > 0");
        Ok(Self {
            d_x,
            d_y,
            weight_sum: 0.0,
            token_count: 0,
            sum_x: vec![0.0; d_x],
            sum_y: vec![0.0; d_y],
            sum_xx: vec![0.0; d_x * d_x],
            sum_xy: vec![0.0; d_x * d_y],
            sum_yy: vec![0.0; d_y * d_y],
            min_y: vec![f64::INFINITY; d_y],
            max_y: vec![f64::NEG_INFINITY; d_y],
        })
    }

    /// Stream one paired sample `(x, y)` with weight `w > 0`.
    pub fn update_one(&mut self, x: &[f64], y: &[f64], weight: f64) -> Result<()> {
        ensure!(
            x.len() == self.d_x && y.len() == self.d_y,
            "sample dim mismatch: expected ({}, {}), got ({}, {})",
            self.d_x,
            self.d_y,
            x.len(),
            y.len()
        );
        ensure!(
            weight > 0.0 && weight.is_finite(),
            "sample weight must be finite and > 0"
        );
        self.weight_sum += weight;
        self.token_count += 1;

        for (i, &xi) in x.iter().enumerate() {
            self.sum_x[i] += weight * xi;
        }
        for (j, &yj) in y.iter().enumerate() {
            self.sum_y[j] += weight * yj;
            if yj < self.min_y[j] {
                self.min_y[j] = yj;
            }
            if yj > self.max_y[j] {
                self.max_y[j] = yj;
            }
        }
        for (i, &xi) in x.iter().enumerate() {
            let wxi = weight * xi;
            let xx_row = &mut self.sum_xx[i * self.d_x..(i + 1) * self.d_x];
            for (k, &xk) in x.iter().enumerate() {
                xx_row[k] += wxi * xk;
            }
            let xy_row = &mut self.sum_xy[i * self.d_y..(i + 1) * self.d_y];
            for (j, &yj) in y.iter().enumerate() {
                xy_row[j] += wxi * yj;
            }
        }
        for (j, &yj) in y.iter().enumerate() {
            let wyj = weight * yj;
            let yy_row = &mut self.sum_yy[j * self.d_y..(j + 1) * self.d_y];
            for (k, &yk) in y.iter().enumerate() {
                yy_row[k] += wyj * yk;
            }
        }
        Ok(())
    }

    /// Stream a batch of paired rows `xs[i] <-> ys[i]` with uniform weight 1.0.
    pub fn update_batch(&mut self, xs: &[Vec<f64>], ys: &[Vec<f64>]) -> Result<()> {
        ensure!(
            xs.len() == ys.len(),
            "batch length mismatch: {} vs {}",
            xs.len(),
            ys.len()
        );
        for (x, y) in xs.iter().zip(ys.iter()) {
            self.update_one(x, y, 1.0)?;
        }
        Ok(())
    }

    /// Return a swapped view `(Y -> X)` at zero extra forward-pass cost.
    pub fn swap(&self) -> Self {
        let mut sum_yx = vec![0.0; self.d_y * self.d_x];
        for i in 0..self.d_x {
            for j in 0..self.d_y {
                sum_yx[j * self.d_x + i] = self.sum_xy[i * self.d_y + j];
            }
        }
        Self {
            d_x: self.d_y,
            d_y: self.d_x,
            weight_sum: self.weight_sum,
            token_count: self.token_count,
            sum_x: self.sum_y.clone(),
            sum_y: self.sum_x.clone(),
            sum_xx: self.sum_yy.clone(),
            sum_xy: sum_yx,
            sum_yy: self.sum_xx.clone(),
            min_y: vec![f64::NEG_INFINITY; self.d_x],
            max_y: vec![f64::INFINITY; self.d_x],
        }
    }

    /// Compute centered `(mu_x, mu_y, M_xx, M_xy, M_yy)` in float64.
    pub fn centered(&self) -> Result<CenteredStats> {
        ensure!(
            self.weight_sum > 0.0,
            "cannot center empty SufficientStats (add paired calibration samples first)"
        );
        let w = self.weight_sum;
        let mu_x: Vec<f64> = self.sum_x.iter().map(|&v| v / w).collect();
        let mu_y: Vec<f64> = self.sum_y.iter().map(|&v| v / w).collect();

        let mut m_xx = vec![0.0; self.d_x * self.d_x];
        for i in 0..self.d_x {
            for k in 0..self.d_x {
                let raw = self.sum_xx[i * self.d_x + k] - w * mu_x[i] * mu_x[k];
                m_xx[i * self.d_x + k] = raw;
            }
        }
        symmetrize_in_place(&mut m_xx, self.d_x);

        let mut m_xy = vec![0.0; self.d_x * self.d_y];
        for i in 0..self.d_x {
            for j in 0..self.d_y {
                m_xy[i * self.d_y + j] = self.sum_xy[i * self.d_y + j] - w * mu_x[i] * mu_y[j];
            }
        }

        let mut m_yy = vec![0.0; self.d_y * self.d_y];
        for j in 0..self.d_y {
            for k in 0..self.d_y {
                let raw = self.sum_yy[j * self.d_y + k] - w * mu_y[j] * mu_y[k];
                m_yy[j * self.d_y + k] = raw;
            }
        }
        symmetrize_in_place(&mut m_yy, self.d_y);

        Ok(CenteredStats {
            mu_x,
            mu_y,
            m_xx,
            m_xy,
            m_yy,
        })
    }

    /// Quantify effective rank (Participation Ratio), linear CKA, and Position-0 attention-sink
    /// collapse risk (per Plato's Imprint §3).
    pub fn diagnose_geometry(&self) -> Result<GeometryDiagnostics> {
        let CenteredStats {
            m_xx, m_xy, m_yy, ..
        } = self.centered()?;
        let (eig_x, _) = jacobi_symmetric_eigen(&m_xx, self.d_x);
        let (eig_y, _) = jacobi_symmetric_eigen(&m_yy, self.d_y);

        let pr_x = participation_ratio(&eig_x);
        let pr_y = participation_ratio(&eig_y);

        let f_xy_sq: f64 = m_xy.iter().map(|v| v * v).sum();
        let f_xx = m_xx.iter().map(|v| v * v).sum::<f64>().sqrt();
        let f_yy = m_yy.iter().map(|v| v * v).sum::<f64>().sqrt();
        let linear_cka = if f_xx > EPS && f_yy > EPS {
            (f_xy_sq / (f_xx * f_yy)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Plato's Imprint §3: no_bos models collapse PR to ~1.01-1.07; < 5.0 when dim >= 16 signals sink spike.
        let sink_thresh = (self.d_x.min(self.d_y) as f64 * 0.15).clamp(1.8, 5.0);
        let source_sink_collapse_risk = pr_x < sink_thresh;
        let target_sink_collapse_risk = pr_y < sink_thresh;

        let recommendation = if source_sink_collapse_risk || target_sink_collapse_risk {
            format!(
                "Attention-sink / outlier axis collapse detected (PR_src={pr_x:.2}, PR_tgt={pr_y:.2}, CKA={linear_cka:.3}): prepend a neutral sink token (\"\\n\") during extraction OR use WhitenedProcrustes (alpha=1.0, gamma=1e-4) per Plato's Imprint."
            )
        } else {
            format!(
                "Clean multi-axis geometry (PR_src={pr_x:.2}, PR_tgt={pr_y:.2}, CKA={linear_cka:.3}): standard variance-matched Plato's Key Procrustes or RescaledRidge is well-conditioned."
            )
        };

        Ok(GeometryDiagnostics {
            source_participation_ratio: pr_x,
            target_participation_ratio: pr_y,
            linear_cka,
            source_sink_collapse_risk,
            target_sink_collapse_risk,
            recommendation,
        })
    }

    /// Fit a closed-form [`LatentBridge`] from accumulated statistics.
    pub fn fit(&self, method: BridgeMethod) -> Result<LatentBridge> {
        let CenteredStats {
            mu_x,
            mu_y,
            m_xx,
            m_xy,
            m_yy,
        } = self.centered()?;
        let target_energy = trace(&m_yy, self.d_y).max(EPS);

        // W_dx_dy has shape [d_x, d_y] (row-vector convention: y_hat = mu_y + (x - mu_x) @ W)
        let (w_dx_dy, scale) = match method {
            BridgeMethod::ProcrustesVariance => {
                let (u, _s, v) = thin_svd(&m_xy, self.d_x, self.d_y);
                let r_rank = self.d_x.min(self.d_y);
                let r_mat = matmul_ab_t(&u, self.d_x, r_rank, &v, self.d_y);
                let proj_energy = projected_energy(&r_mat, &m_xx, self.d_x, self.d_y).max(EPS);
                let s = (target_energy / proj_energy).sqrt();
                let scaled: Vec<f64> = r_mat.into_iter().map(|val| val * s).collect();
                (scaled, s)
            }
            BridgeMethod::WhitenedProcrustes { alpha, gamma } => {
                ensure!(
                    (0.0..=1.0).contains(&alpha) && gamma > 0.0,
                    "WhitenedProcrustes requires alpha in [0,1] and gamma > 0"
                );
                let r = self.d_x.min(self.d_y);
                let (lam_x_all, v_x_all) = jacobi_symmetric_eigen(&m_xx, self.d_x);
                let (lam_y_all, v_y_all) = jacobi_symmetric_eigen(&m_yy, self.d_y);
                let lam_x = &lam_x_all[..r];
                let lam_y = &lam_y_all[..r];
                let v_x = slice_first_cols(&v_x_all, self.d_x, self.d_x, r); // [d_x, r]
                let v_y = slice_first_cols(&v_y_all, self.d_y, self.d_y, r); // [d_y, r]

                let mean_lx = (lam_x.iter().map(|v| v.max(0.0)).sum::<f64>() / r as f64).max(EPS);
                let mean_ly = (lam_y.iter().map(|v| v.max(0.0)).sum::<f64>() / r as f64).max(EPS);
                let gx = gamma * mean_lx;
                let gy = gamma * mean_ly;

                // Spectral whitening & re-coloring factors in top-r eigenbases (Plato's Imprint Eq. 02)
                let wx_inv: Vec<f64> = lam_x
                    .iter()
                    .map(|&l| (l.max(0.0) + gx).powf(-0.5 * alpha))
                    .collect();
                let wy_inv: Vec<f64> = lam_y
                    .iter()
                    .map(|&l| (l.max(0.0) + gy).powf(-0.5 * alpha))
                    .collect();
                let wy_pos: Vec<f64> = lam_y
                    .iter()
                    .map(|&l| (l.max(0.0) + gy).powf(0.5 * alpha))
                    .collect();

                // Whitened cross-covariance in top-r eigenbases: C_tilde = D_x^(-a/2) V_x^T M_xy V_y D_y^(-a/2) [r, r]
                let vx_t_mxy = matmul_at_b(&v_x, self.d_x, r, &m_xy, self.d_y); // [r, d_y]
                let mut core = matmul(&vx_t_mxy, r, self.d_y, &v_y, r); // [r, r]
                for i in 0..r {
                    for j in 0..r {
                        core[i * r + j] *= wx_inv[i] * wy_inv[j];
                    }
                }
                let (u, _s, v) = thin_svd(&core, r, r);
                let mut r_w = matmul_ab_t(&u, r, r, &v, r); // [r, r]

                // Re-color: M_raw = V_x diag(wx_inv) R_w diag(wy_pos) V_y^T  ([d_x, d_y])
                for i in 0..r {
                    for j in 0..r {
                        r_w[i * r + j] *= wx_inv[i] * wy_pos[j];
                    }
                }
                let vx_rw = matmul(&v_x, self.d_x, r, &r_w, r); // [d_x, r]
                let m_raw = matmul_ab_t(&vx_rw, self.d_x, r, &v_y, self.d_y); // [d_x, d_y]

                let proj_energy = projected_energy(&m_raw, &m_xx, self.d_x, self.d_y).max(EPS);
                let s = (target_energy / proj_energy).sqrt();
                let scaled: Vec<f64> = m_raw.into_iter().map(|val| val * s).collect();
                (scaled, s)
            }
            BridgeMethod::RescaledRidge { alpha } => {
                ensure!(alpha >= 0.0, "Ridge alpha must be >= 0");
                let mean_var_x = (trace(&m_xx, self.d_x) / self.d_x as f64).max(EPS);
                let lambda = (alpha * mean_var_x).max(1e-9);
                let mut a = m_xx.clone();
                for i in 0..self.d_x {
                    a[i * self.d_x + i] += lambda;
                }
                let w_raw = cholesky_solve_multi(&a, &m_xy, self.d_x, self.d_y)?;
                let proj_energy = projected_energy(&w_raw, &m_xx, self.d_x, self.d_y).max(EPS);
                let s = (target_energy / proj_energy).sqrt();
                let scaled: Vec<f64> = w_raw.into_iter().map(|val| val * s).collect();
                (scaled, s)
            }
            BridgeMethod::PcaProcrustes { rank } => {
                let r = rank.clamp(1, self.d_x.min(self.d_y));
                let (_, v_x) = jacobi_symmetric_eigen(&m_xx, self.d_x);
                let (_, v_y) = jacobi_symmetric_eigen(&m_yy, self.d_y);
                // Extract top-r columns (eigenvalues sorted descending)
                let q_x = slice_first_cols(&v_x, self.d_x, self.d_x, r);
                let q_y = slice_first_cols(&v_y, self.d_y, self.d_y, r);
                let qx_t_mxy = matmul_at_b(&q_x, self.d_x, r, &m_xy, self.d_y);
                let core = matmul(&qx_t_mxy, r, self.d_y, &q_y, r); // [r, r]
                let (u, _s, v) = thin_svd(&core, r, r);
                let r_core = matmul_ab_t(&u, r, r, &v, r);
                let qx_rc = matmul(&q_x, self.d_x, r, &r_core, r);
                let r_full = matmul_ab_t(&qx_rc, self.d_x, r, &q_y, self.d_y);
                let proj_energy = projected_energy(&r_full, &m_xx, self.d_x, self.d_y).max(EPS);
                let s = (target_energy / proj_energy).sqrt();
                let scaled: Vec<f64> = r_full.into_iter().map(|val| val * s).collect();
                (scaled, s)
            }
        };

        // Store weight in [d_target, d_source] (column-vector linear-layer convention: y = mu_y + W (x - mu_x))
        let mut weight_out_in = vec![0.0; self.d_y * self.d_x];
        for i in 0..self.d_x {
            for j in 0..self.d_y {
                weight_out_in[j * self.d_x + i] = w_dx_dy[i * self.d_y + j];
            }
        }

        let target_min: Vec<f64> = self
            .min_y
            .iter()
            .map(|&v| if v.is_finite() { v } else { -1e6 })
            .collect();
        let target_max: Vec<f64> = self
            .max_y
            .iter()
            .map(|&v| if v.is_finite() { v } else { 1e6 })
            .collect();

        Ok(LatentBridge {
            d_source: self.d_x,
            d_target: self.d_y,
            method,
            scale,
            calibration_samples: self.token_count,
            mu_x,
            mu_y,
            weight: weight_out_in,
            target_min,
            target_max,
        })
    }
}

/// Calibrated read-only affine cross-model latent bridge (`y_hat = mu_y + W * (x - mu_x)`).
///
/// Strictly Restart-Test compatible: never touches base model weights and can be hot-swapped or
/// removed instantaneously.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentBridge {
    pub d_source: usize,
    pub d_target: usize,
    pub method: BridgeMethod,
    pub scale: f64,
    pub calibration_samples: usize,
    pub mu_x: Vec<f64>,
    pub mu_y: Vec<f64>,
    /// Row-major `[d_target, d_source]`.
    pub weight: Vec<f64>,
    /// RISE calibrated per-dimension min bounds in target space.
    pub target_min: Vec<f64>,
    /// RISE calibrated per-dimension max bounds in target space.
    pub target_max: Vec<f64>,
}

impl LatentBridge {
    /// Project a single source hidden-state vector `x` (`d_source`) into target space (`d_target`).
    pub fn project(&self, x: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            x.len() == self.d_source,
            "bridge input dim mismatch: expected {}, got {}",
            self.d_source,
            x.len()
        );
        let mut out = self.mu_y.clone();
        for (row_idx, out_val) in out.iter_mut().enumerate() {
            let w_row = &self.weight[row_idx * self.d_source..(row_idx + 1) * self.d_source];
            let mut acc = 0.0;
            for j in 0..self.d_source {
                acc += w_row[j] * (x[j] - self.mu_x[j]);
            }
            *out_val += acc;
        }
        Ok(out)
    }

    /// Project a float32 vector (for direct zero-libc `OPTLOOP1` hidden-state hops) with RISE
    /// Representation Scale Verification (`margin >= 1.0`, e.g. `1.25` allows 25% span headroom).
    pub fn project_f32_with_rsv(&self, x: &[f32], margin: f64) -> Result<(Vec<f32>, RsvVerdict)> {
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let (y64, verdict) = self.project_with_rsv(&x64, margin)?;
        Ok((y64.into_iter().map(|v| v as f32).collect(), verdict))
    }

    /// Project `x` and verify every output coordinate stays within calibrated RISE `[min, max]` bounds.
    pub fn project_with_rsv(&self, x: &[f64], margin: f64) -> Result<(Vec<f64>, RsvVerdict)> {
        let y = self.project(x)?;
        let verdict = self.verify_rsv(&y, margin);
        Ok((y, verdict))
    }

    /// Verify whether a target-space activation vector respects calibrated RISE scale bounds.
    pub fn verify_rsv(&self, y: &[f64], margin: f64) -> RsvVerdict {
        let m = margin.max(1.0);
        let mut out_of_range = 0usize;
        let mut max_overshoot = 0.0_f64;

        for (i, &val) in y.iter().enumerate() {
            if !val.is_finite() {
                out_of_range += 1;
                max_overshoot = f64::INFINITY;
                continue;
            }
            let lo = self.target_min[i];
            let hi = self.target_max[i];
            let mid = 0.5 * (lo + hi);
            let half = (0.5 * (hi - lo)).max(1e-6);
            let allowed_lo = mid - m * half;
            let allowed_hi = mid + m * half;
            if val < allowed_lo {
                out_of_range += 1;
                max_overshoot = max_overshoot.max((allowed_lo - val) / half);
            } else if val > allowed_hi {
                out_of_range += 1;
                max_overshoot = max_overshoot.max((val - allowed_hi) / half);
            }
        }

        RsvVerdict {
            passed: out_of_range == 0,
            out_of_range_dims: out_of_range,
            max_overshoot_ratio: max_overshoot,
        }
    }

    /// Analytically compose `A -> Hub` (`self`) and `Hub -> B` (`next`) into a single zero-overhead
    /// affine map `A -> B` (Hazy Research 99% chained rotation retention + ComfyUI-PlatoKeys Hub).
    pub fn compose(&self, next: &LatentBridge) -> Result<LatentBridge> {
        ensure!(
            self.d_target == next.d_source,
            "cannot compose bridges: first target dim {} != second source dim {}",
            self.d_target,
            next.d_source
        );
        // W_comp = W2 [d_b, d_hub] @ W1 [d_hub, d_a] -> [d_b, d_a]
        let weight = matmul(
            &next.weight,
            next.d_target,
            next.d_source,
            &self.weight,
            self.d_source,
        );
        // mu_y_comp = mu_y2 + W2 (mu_y1 - mu_x2)
        let mut mu_y = next.mu_y.clone();
        for (r, val) in mu_y.iter_mut().enumerate() {
            let row = &next.weight[r * next.d_source..(r + 1) * next.d_source];
            let mut acc = 0.0;
            for k in 0..next.d_source {
                acc += row[k] * (self.mu_y[k] - next.mu_x[k]);
            }
            *val += acc;
        }
        Ok(LatentBridge {
            d_source: self.d_source,
            d_target: next.d_target,
            method: self.method,
            scale: self.scale * next.scale,
            calibration_samples: self.calibration_samples.min(next.calibration_samples),
            mu_x: self.mu_x.clone(),
            mu_y,
            weight,
            target_min: next.target_min.clone(),
            target_max: next.target_max.clone(),
        })
    }

    /// Evaluate bridge quality on held-out paired activations `(xs, ys)`.
    pub fn evaluate(
        &self,
        xs: &[Vec<f64>],
        ys: &[Vec<f64>],
        rsv_margin: f64,
    ) -> Result<BridgeEvalMetrics> {
        ensure!(
            !xs.is_empty() && xs.len() == ys.len(),
            "evaluation requires non-empty equal-length paired slices"
        );
        let n = xs.len();
        let d = self.d_target;
        let mut preds = Vec::with_capacity(n);
        let mut cos_sum = 0.0;
        let mut ctr_cos_sum = 0.0;
        let mut err_sq_sum = 0.0;
        let mut y_sq_sum = 0.0;
        let mut y_ctr_sq_sum = 0.0;
        let mut norm_ratio_sum = 0.0;
        let mut rsv_passes = 0usize;

        let mut mean_y = vec![0.0; d];
        for y in ys {
            for (j, &v) in y.iter().enumerate() {
                mean_y[j] += v;
            }
        }
        for v in &mut mean_y {
            *v /= n as f64;
        }

        for (x, y) in xs.iter().zip(ys.iter()) {
            let (yh, rsv) = self.project_with_rsv(x, rsv_margin)?;
            if rsv.passed {
                rsv_passes += 1;
            }
            let dot: f64 = yh.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
            let nyh = yh.iter().map(|v| v * v).sum::<f64>().sqrt();
            let ny = y.iter().map(|v| v * v).sum::<f64>().sqrt();
            if nyh > EPS && ny > EPS {
                cos_sum += dot / (nyh * ny);
                norm_ratio_sum += nyh / ny;
            }

            let mut cdot = 0.0;
            let mut cnyh_sq = 0.0;
            let mut cny_sq = 0.0;
            for j in 0..d {
                let dyh = yh[j] - mean_y[j];
                let dy = y[j] - mean_y[j];
                cdot += dyh * dy;
                cnyh_sq += dyh * dyh;
                cny_sq += dy * dy;
                let e = yh[j] - y[j];
                err_sq_sum += e * e;
                y_sq_sum += y[j] * y[j];
            }
            y_ctr_sq_sum += cny_sq;
            if cnyh_sq > EPS && cny_sq > EPS {
                ctr_cos_sum += cdot / (cnyh_sq.sqrt() * cny_sq.sqrt());
            }
            preds.push(yh);
        }

        // Per-channel std Pearson correlation (`ChStdR` from ComfyUI-PlatoKeys)
        let std_y = channel_stds(ys, d);
        let std_yh = channel_stds(&preds, d);
        let channel_std_corr = pearson_corr(&std_yh, &std_y);

        let rel_l2 = if y_sq_sum > EPS {
            (err_sq_sum / y_sq_sum).sqrt()
        } else {
            0.0
        };
        let r2 = if y_ctr_sq_sum > EPS {
            1.0 - (err_sq_sum / y_ctr_sq_sum)
        } else {
            0.0
        };

        Ok(BridgeEvalMetrics {
            token_cosine: cos_sum / n as f64,
            centered_cosine: ctr_cos_sum / n as f64,
            rel_l2,
            r2,
            norm_ratio: norm_ratio_sum / n as f64,
            channel_std_corr,
            rsv_pass_rate: rsv_passes as f64 / n as f64,
        })
    }

    /// Persist a read-only `OPTBRDG1` binary bridge artifact to disk (float32 compact wire format).
    pub fn save_binary(&self, path: &Path) -> Result<()> {
        let mut buf = Vec::with_capacity(
            32 + (self.d_source + 3 * self.d_target + self.d_source * self.d_target) * 4,
        );
        buf.extend_from_slice(OPTBRIDGE_MAGIC);
        buf.extend_from_slice(&(self.d_source as u32).to_le_bytes());
        buf.extend_from_slice(&(self.d_target as u32).to_le_bytes());
        buf.extend_from_slice(&(self.calibration_samples as u32).to_le_bytes());
        buf.extend_from_slice(&(self.scale as f32).to_le_bytes());
        let method_tag: u32 = match self.method {
            BridgeMethod::ProcrustesVariance => 1,
            BridgeMethod::WhitenedProcrustes { .. } => 2,
            BridgeMethod::RescaledRidge { .. } => 3,
            BridgeMethod::PcaProcrustes { .. } => 4,
        };
        buf.extend_from_slice(&method_tag.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

        for &v in &self.mu_x {
            buf.extend_from_slice(&(v as f32).to_le_bytes());
        }
        for &v in &self.mu_y {
            buf.extend_from_slice(&(v as f32).to_le_bytes());
        }
        for &v in &self.weight {
            buf.extend_from_slice(&(v as f32).to_le_bytes());
        }
        for &v in &self.target_min {
            buf.extend_from_slice(&(v as f32).to_le_bytes());
        }
        for &v in &self.target_max {
            buf.extend_from_slice(&(v as f32).to_le_bytes());
        }
        fs::write(path, buf)?;
        Ok(())
    }

    /// Load a binary `OPTBRDG1` bridge artifact from disk.
    pub fn load_binary(path: &Path) -> Result<Self> {
        let data = fs::read(path)?;
        ensure!(
            data.len() >= 32 && &data[0..8] == OPTBRIDGE_MAGIC,
            "invalid OPTBRDG1 bridge header"
        );
        let d_source = u32::from_le_bytes(data[8..12].try_into()?) as usize;
        let d_target = u32::from_le_bytes(data[12..16].try_into()?) as usize;
        let calibration_samples = u32::from_le_bytes(data[16..20].try_into()?) as usize;
        let scale = f32::from_le_bytes(data[20..24].try_into()?) as f64;
        let method_tag = u32::from_le_bytes(data[24..28].try_into()?);
        let method = match method_tag {
            1 => BridgeMethod::ProcrustesVariance,
            2 => BridgeMethod::WhitenedProcrustes {
                alpha: 0.5,
                gamma: 0.05,
            },
            3 => BridgeMethod::RescaledRidge { alpha: 1e-2 },
            4 => BridgeMethod::PcaProcrustes {
                rank: d_source.min(d_target),
            },
            _ => bail!("unknown OPTBRDG1 method tag {method_tag}"),
        };

        let expected = 32 + (d_source + 3 * d_target + d_source * d_target) * 4;
        ensure!(
            data.len() == expected,
            "OPTBRDG1 byte size mismatch: expected {}, got {}",
            expected,
            data.len()
        );
        let mut off = 32usize;
        let mut take_vec = |len: usize| -> Result<Vec<f64>> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                let f = f32::from_le_bytes(data[off..off + 4].try_into()?) as f64;
                v.push(f);
                off += 4;
            }
            Ok(v)
        };
        let mu_x = take_vec(d_source)?;
        let mu_y = take_vec(d_target)?;
        let weight = take_vec(d_target * d_source)?;
        let target_min = take_vec(d_target)?;
        let target_max = take_vec(d_target)?;

        Ok(Self {
            d_source,
            d_target,
            method,
            scale,
            calibration_samples,
            mu_x,
            mu_y,
            weight,
            target_min,
            target_max,
        })
    }
}

/// Verified late-2026 model architecture compatibility entry (ground-truthed against primary
/// model cards for continuous latent looping vs Plato's Key / J-Comm cross-model bridging).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLatentCompatibility {
    pub model_id: String,
    pub architecture_kind: String,
    pub is_dense: bool,
    pub has_ple_ngram_table: bool,
    pub is_natively_looped: bool,
    pub direct_coconut_latent_loop_ready: bool,
    pub plato_bridge_recommended: bool,
    pub notes: String,
}

/// Return the verified December 2026 architecture compatibility catalog (correcting common
/// misconceptions around Qwen4-35B-A3B PLE, Inkling-2-Mini MoE, and Gemma-4-E2B/E4B PLE).
pub fn verified_architecture_catalog() -> Vec<ModelLatentCompatibility> {
    vec![
        ModelLatentCompatibility {
            model_id: "Qwen/Qwen4-35B-A3B".into(),
            architecture_kind: "Hybrid Gated DeltaNet + Sparse Attention MoE + 20.5B PLE + 2B MTP (57B total / ~3.8B active)".into(),
            is_dense: false,
            has_ple_ngram_table: true,
            is_natively_looped: false,
            direct_coconut_latent_loop_ready: false,
            plato_bridge_recommended: true,
            notes: "Excellent local CoT/agentic backbone (NVMe/RAM PLE offload; LookAtMyQuant 14.7GB/3.5GB splits), but discrete-token Layer-2 PLE table + 256-expert MoE router block pure continuous latent loops; use as a frozen recipient via Whitened Procrustes / J-Comm or use Swift-Qwen4-35B-A3B.".into(),
        },
        ModelLatentCompatibility {
            model_id: "thinkingmachines/Inkling-2-Mini".into(),
            architecture_kind: "Looped Sparse MoE (26.4B total / 3.4B active, middle 12 layers looped 3x)".into(),
            is_dense: false,
            has_ple_ngram_table: false,
            is_natively_looped: true,
            direct_coconut_latent_loop_ready: false,
            plato_bridge_recommended: true,
            notes: "Natively looped 3x transformer, but it IS a sparse MoE (26.4B/3.4B active) — not dense; router stability still matters for custom BPTT.".into(),
        },
        ModelLatentCompatibility {
            model_id: "Qwen/Qwen3.8-27B".into(),
            architecture_kind: "Dense Multimodal Transformer (27B, Apache 2.0)".into(),
            is_dense: true,
            has_ple_ngram_table: false,
            is_natively_looped: false,
            direct_coconut_latent_loop_ready: true,
            plato_bridge_recommended: true,
            notes: "Clean dense residual stream with no MoE router or PLE table; meets >=27B Restart-Test scale floor and supports direct continuous latent loops / MLP readout attachment.".into(),
        },
        ModelLatentCompatibility {
            model_id: "google/gemma-4-31B-it".into(),
            architecture_kind: "Dense Multimodal Transformer (31B, Apache 2.0)".into(),
            is_dense: true,
            has_ple_ngram_table: false,
            is_natively_looped: false,
            direct_coconut_latent_loop_ready: true,
            plato_bridge_recommended: true,
            notes: "Pure dense 31B without PLE (unlike E2B/E4B edge tiers); suitable for clean latent-loop experiments and >=27B Restart-Test weight delta gates.".into(),
        },
        ModelLatentCompatibility {
            model_id: "google/gemma-4-E2B-it".into(),
            architecture_kind: "Edge Dense + Per-Layer Embeddings (PLE, effective 2B)".into(),
            is_dense: true,
            has_ple_ngram_table: true,
            is_natively_looped: false,
            direct_coconut_latent_loop_ready: false,
            plato_bridge_recommended: true,
            notes: "WARNING: 'E' stands for Effective parameters via Per-Layer Embeddings (PLE) indexed by discrete token IDs — requires PLE bypass/adapter for continuous latent feedback; great as a fast edge encoder bridged via ComfyUI-PlatoKeys.".into(),
        },
        ModelLatentCompatibility {
            model_id: "Qwen/Qwen3.5-4B".into(),
            architecture_kind: "Small Dense Multimodal Transformer (4B, Apache 2.0)".into(),
            is_dense: true,
            has_ple_ngram_table: false,
            is_natively_looped: false,
            direct_coconut_latent_loop_ready: true,
            plato_bridge_recommended: true,
            notes: "Clean dense 4B single-GPU target for COCONUT/Sophontic-style latent reasoning prototyping or serving as a small donor bridged into larger frozen recipients.".into(),
        },
        ModelLatentCompatibility {
            model_id: "mistralai/Ministral-3-3B-Reasoning-2512".into(),
            architecture_kind: "Small Dense Vision-Language Reasoning Transformer (3.4B)".into(),
            is_dense: true,
            has_ple_ngram_table: false,
            is_natively_looped: false,
            direct_coconut_latent_loop_ready: true,
            plato_bridge_recommended: true,
            notes: "Clean dense 3.4B reasoning model (<8 GiB quantized); no MoE router or PLE table.".into(),
        },
    ]
}

/// Run a deterministic end-to-end synthetic calibration & evaluation demo (including optional
/// Position-0 Attention-Sink collapse simulation and Platonic Hub A->Hub->B chaining check).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeDemoReport {
    pub d_source: usize,
    pub d_target: usize,
    pub simulate_sink_collapse: bool,
    pub geometry: GeometryDiagnostics,
    pub procrustes_metrics: BridgeEvalMetrics,
    pub whitened_metrics: BridgeEvalMetrics,
    pub ridge_metrics: BridgeEvalMetrics,
    pub hub_chain_metrics: Option<BridgeEvalMetrics>,
}

pub fn run_synthetic_bridge_demo(
    d_source: usize,
    d_target: usize,
    simulate_sink_collapse: bool,
    test_hub_chain: bool,
) -> Result<BridgeDemoReport> {
    ensure!(
        (4..=128).contains(&d_source) && (4..=128).contains(&d_target),
        "demo dims should be in 4..=128 for fast CPU Jacobi/SVD"
    );
    let n_train = (d_source.max(d_target) * 3).max(96);
    let n_val = 48;
    let total = n_train + n_val;

    // Deterministic synthetic latent constellation in shared subspace r = min(d_source, d_target)
    let r = d_source.min(d_target);
    let mut rng = SplitMix64(0x504C_4154_4F5F_4B45);

    // Random orthogonal-ish mixing frames for source and target
    let basis_x = random_orthonormal_cols(d_source, r, &mut rng); // [d_source, r]
    let basis_y = random_orthonormal_cols(d_target, r, &mut rng); // [d_target, r]
    let mut xs = Vec::with_capacity(total);
    let mut ys = Vec::with_capacity(total);

    for _ in 0..total {
        let mut z = vec![0.0; r];
        for (k, zk) in z.iter_mut().enumerate() {
            let decay = 1.0 / (1.0 + 0.08 * k as f64);
            *zk = rng.next_normal() * decay;
        }
        let mut x = vec![0.0; d_source];
        for i in 0..d_source {
            let mut acc = 0.0;
            for (k, &zk) in z.iter().enumerate() {
                acc += basis_x[i * r + k] * zk;
            }
            x[i] = acc + 0.015 * rng.next_normal() + 0.35;
        }
        if simulate_sink_collapse {
            // Simulate a giant Position-0 attention-sink anisotropy spike along coord 0 (Plato's Imprint §3):
            // 45x outlier variance on one axis crushes PR -> ~1.01 and linear CKA < 0.08 when unwhitened!
            x[0] = (x[0] - 0.35) * 45.0 + 180.0;
        }

        let mut y = vec![0.0; d_target];
        for j in 0..d_target {
            let mut acc = 0.0;
            for (k, &zk) in z.iter().enumerate() {
                acc += basis_y[j * r + k] * zk;
            }
            // Mild anisotropic channel scaling + global radius 2.2x
            let ch_scale = 2.2 * (1.0 + 0.15 * ((j % 5) as f64 - 2.0));
            y[j] = ch_scale * acc + 0.02 * rng.next_normal() - 0.50;
        }
        xs.push(x);
        ys.push(y);
    }

    let (x_tr, x_va) = xs.split_at(n_train);
    let (y_tr, y_va) = ys.split_at(n_train);

    let mut stats = SufficientStats::new(d_source, d_target)?;
    stats.update_batch(x_tr, y_tr)?;
    let geometry = stats.diagnose_geometry()?;

    let b_proc = stats.fit(BridgeMethod::ProcrustesVariance)?;
    let b_white = stats.fit(BridgeMethod::WhitenedProcrustes {
        alpha: 1.0,
        gamma: 1e-4,
    })?;
    let b_ridge = stats.fit(BridgeMethod::RescaledRidge { alpha: 1e-2 })?;

    let procrustes_metrics = b_proc.evaluate(x_va, y_va, 1.35)?;
    let whitened_metrics = b_white.evaluate(x_va, y_va, 1.35)?;
    let ridge_metrics = b_ridge.evaluate(x_va, y_va, 1.35)?;

    let hub_chain_metrics = if test_hub_chain {
        // Construct intermediate Platonic Hub space of width d_hub = max(r, (d_source + d_target)/2)
        let d_hub = r.max((d_source + d_target) / 2);
        let basis_h = random_orthonormal_cols(d_hub, r, &mut rng);
        let mut hs_tr = Vec::with_capacity(n_train);
        for (x_row, y_row) in x_tr.iter().zip(y_tr.iter()) {
            // Reconstruct shared latent coords cleanly from target basis for hub simulation
            let mut h = vec![0.0; d_hub];
            for k in 0..r {
                let mut zk = 0.0;
                for (j, &yj) in y_row.iter().enumerate() {
                    let ch_scale = 2.2 * (1.0 + 0.15 * ((j % 5) as f64 - 2.0));
                    zk += basis_y[j * r + k] * ((yj + 0.50) / ch_scale);
                }
                for i in 0..d_hub {
                    h[i] += basis_h[i * r + k] * zk;
                }
            }
            let _ = x_row;
            hs_tr.push(h);
        }
        let mut s_ah = SufficientStats::new(d_source, d_hub)?;
        s_ah.update_batch(x_tr, &hs_tr)?;
        let mut s_hb = SufficientStats::new(d_hub, d_target)?;
        s_hb.update_batch(&hs_tr, y_tr)?;
        let m_ah = if simulate_sink_collapse {
            BridgeMethod::WhitenedProcrustes {
                alpha: 1.0,
                gamma: 1e-4,
            }
        } else {
            BridgeMethod::ProcrustesVariance
        };
        let b_ah = s_ah.fit(m_ah)?;
        let b_hb = s_hb.fit(BridgeMethod::ProcrustesVariance)?;
        let b_chained = b_ah.compose(&b_hb)?;
        Some(b_chained.evaluate(x_va, y_va, 1.35)?)
    } else {
        None
    };

    Ok(BridgeDemoReport {
        d_source,
        d_target,
        simulate_sink_collapse,
        geometry,
        procrustes_metrics,
        whitened_metrics,
        ridge_metrics,
        hub_chain_metrics,
    })
}

// ============================================================================
// Pure-Rust Float64 Linear Algebra Primitives (Zero Unsafe, Zero External Deps)
// ============================================================================

fn symmetrize_in_place(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = avg;
            a[j * n + i] = avg;
        }
    }
}

fn trace(a: &[f64], n: usize) -> f64 {
    (0..n).map(|i| a[i * n + i]).sum()
}

fn participation_ratio(eigs: &[f64]) -> f64 {
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    for &l in eigs {
        let lp = l.max(0.0);
        s1 += lp;
        s2 += lp * lp;
    }
    if s2 > EPS {
        (s1 * s1) / s2
    } else {
        0.0
    }
}

/// Matrix multiply `A [m, k] * B [k, n] -> C [m, n]` (row-major).
fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (p, &aik) in a_row.iter().enumerate() {
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += aik * b_row[j];
            }
        }
    }
    c
}

/// Matrix multiply `A^T [k, m] * B [m, n] -> C [k, n]` where `A` is `[m, k]`.
fn matmul_at_b(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; k * n];
    for p in 0..m {
        let a_row = &a[p * k..(p + 1) * k];
        let b_row = &b[p * n..(p + 1) * n];
        for (i, &api) in a_row.iter().enumerate() {
            if api == 0.0 {
                continue;
            }
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] += api * b_row[j];
            }
        }
    }
    c
}

/// Matrix multiply `A [m, k] * B^T [k, n] -> C [m, n]` where `B` is `[n, k]`.
fn matmul_ab_t(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0;
            for p in 0..k {
                acc += a_row[p] * b_row[p];
            }
            c[i * n + j] = acc;
        }
    }
    c
}

fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; n * m];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

/// Compute `tr(W^T M_xx W)` where `W` is `[d_x, d_y]` and `M_xx` is `[d_x, d_x]`.
fn projected_energy(w_dx_dy: &[f64], m_xx: &[f64], d_x: usize, d_y: usize) -> f64 {
    let m_w = matmul(m_xx, d_x, d_x, w_dx_dy, d_y);
    w_dx_dy.iter().zip(m_w.iter()).map(|(a, b)| a * b).sum()
}

fn slice_first_cols(mat: &[f64], rows: usize, cols: usize, keep: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * keep];
    for r in 0..rows {
        out[r * keep..(r + 1) * keep].copy_from_slice(&mat[r * cols..r * cols + keep]);
    }
    out
}

/// Classic cyclic Jacobi eigendecomposition for symmetric `n x n` float64 matrices.
/// Returns `(eigenvalues_desc, eigenvectors_cols_row_major [n, n])`.
fn jacobi_symmetric_eigen(sym: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = sym.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        return (if n == 1 { vec![a[0]] } else { vec![] }, v);
    }

    let max_sweeps = 64usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-14 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * n + p] = new_kp;
                    a[p * n + k] = new_kp;
                    a[k * n + q] = new_kq;
                    a[q * n + k] = new_kq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    let mut pairs: Vec<(usize, f64)> = (0..n).map(|i| (i, a[i * n + i])).collect();
    pairs.sort_by(|x, y| y.1.total_cmp(&x.1));

    let mut eigs = Vec::with_capacity(n);
    let mut vecs = vec![0.0; n * n];
    for (new_col, &(old_col, val)) in pairs.iter().enumerate() {
        eigs.push(val);
        for row in 0..n {
            vecs[row * n + new_col] = v[row * n + old_col];
        }
    }
    (eigs, vecs)
}

/// Exact thin SVD `M [m, n] = U [m, r] * diag(S [r]) * V^T [r, n]`, where `r = min(m, n)`.
/// Returns `(U [m, r], S [r], V [n, r])`.
fn thin_svd(m_mat: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if m < n {
        let mt = transpose(m_mat, m, n);
        let (u_t, s, v_t) = thin_svd(&mt, n, m);
        return (v_t, s, u_t);
    }
    // Now m >= n, r = n
    let r = n;
    let gram = matmul_at_b(m_mat, m, n, m_mat, n); // [n, n] symmetric PSD
    let (eigs, v) = jacobi_symmetric_eigen(&gram, n);
    let s: Vec<f64> = eigs.iter().map(|&l| l.max(0.0).sqrt()).collect();
    let mv = matmul(m_mat, m, n, &v, r); // [m, r]

    let mut u = vec![0.0; m * r];
    let tol = s.first().copied().unwrap_or(0.0) * 1e-10 + 1e-12;
    let mut filled = vec![false; r];
    for col in 0..r {
        if s[col] > tol {
            let inv = 1.0 / s[col];
            for row in 0..m {
                u[row * r + col] = mv[row * r + col] * inv;
            }
            filled[col] = true;
        }
    }

    // Complete any zero-singular-value columns via Modified Gram-Schmidt so U^T U = I_r strictly.
    for col in 0..r {
        if filled[col] {
            continue;
        }
        for cand in 0..m {
            let mut vec_col = vec![0.0; m];
            vec_col[cand] = 1.0;
            for prev in 0..r {
                if !filled[prev] {
                    continue;
                }
                let dot: f64 = (0..m).map(|row| vec_col[row] * u[row * r + prev]).sum();
                for row in 0..m {
                    vec_col[row] -= dot * u[row * r + prev];
                }
            }
            let norm = vec_col.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-6 {
                for row in 0..m {
                    u[row * r + col] = vec_col[row] / norm;
                }
                filled[col] = true;
                break;
            }
        }
    }

    (u, s, v)
}

/// Cholesky solver for SPD system `A [n, n] X [n, k] = B [n, k]`.
fn cholesky_solve_multi(a: &[f64], b: &[f64], n: usize, k: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for p in 0..j {
                sum -= l[i * n + p] * l[j * n + p];
            }
            if i == j {
                if sum <= 1e-15 {
                    bail!("Cholesky failed: matrix not strictly positive definite at pivot {i}");
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    let mut x = vec![0.0; n * k];
    let mut y_col = vec![0.0; n];
    for col in 0..k {
        // Forward substitution L y = b_col
        for i in 0..n {
            let mut sum = b[i * k + col];
            for p in 0..i {
                sum -= l[i * n + p] * y_col[p];
            }
            y_col[i] = sum / l[i * n + i];
        }
        // Backward substitution L^T x_col = y
        for i in (0..n).rev() {
            let mut sum = y_col[i];
            for p in (i + 1)..n {
                sum -= l[p * n + i] * x[p * k + col];
            }
            x[i * k + col] = sum / l[i * n + i];
        }
    }
    Ok(x)
}

fn channel_stds(rows: &[Vec<f64>], d: usize) -> Vec<f64> {
    let n = rows.len().max(1) as f64;
    let mut mean = vec![0.0; d];
    for row in rows {
        for j in 0..d {
            mean[j] += row[j];
        }
    }
    for v in &mut mean {
        *v /= n;
    }
    let mut var = vec![0.0; d];
    for row in rows {
        for j in 0..d {
            let diff = row[j] - mean[j];
            var[j] += diff * diff;
        }
    }
    var.into_iter().map(|v| (v / n).sqrt()).collect()
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let ma: f64 = a.iter().take(n).sum::<f64>() / n as f64;
    let mb: f64 = b.iter().take(n).sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for i in 0..n {
        let xa = a[i] - ma;
        let xb = b[i] - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    if da > EPS && db > EPS {
        (num / (da.sqrt() * db.sqrt())).clamp(-1.0, 1.0)
    } else {
        1.0
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn random_orthonormal_cols(rows: usize, cols: usize, rng: &mut SplitMix64) -> Vec<f64> {
    let mut raw = vec![0.0; rows * cols];
    for v in &mut raw {
        *v = rng.next_normal();
    }
    let (u, _, _) = thin_svd(&raw, rows, cols);
    u
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_platos_key_orthogonal_recovery_equal_dims() {
        let d = 16;
        let mut rng = SplitMix64(42);
        let q_true = random_orthonormal_cols(d, d, &mut rng);
        let scale_true = 2.75;
        let mu_x_true: Vec<f64> = (0..d).map(|i| 0.2 * i as f64 - 1.0).collect();
        let mu_y_true: Vec<f64> = (0..d).map(|i| -0.15 * i as f64 + 0.5).collect();

        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for _ in 0..80 {
            let x: Vec<f64> = (0..d)
                .map(|i| mu_x_true[i] + rng.next_normal() * 1.2)
                .collect();
            let mut y = mu_y_true.clone();
            for j in 0..d {
                let mut acc = 0.0;
                for i in 0..d {
                    acc += (x[i] - mu_x_true[i]) * q_true[i * d + j];
                }
                y[j] += scale_true * acc;
            }
            xs.push(x);
            ys.push(y);
        }

        let mut stats = SufficientStats::new(d, d).unwrap();
        stats.update_batch(&xs[..60], &ys[..60]).unwrap();
        let bridge = stats.fit(BridgeMethod::ProcrustesVariance).unwrap();
        let metrics = bridge.evaluate(&xs[60..], &ys[60..], 1.5).unwrap();

        assert!(metrics.rel_l2 < 1e-8, "rel_l2 was {}", metrics.rel_l2);
        assert!(metrics.centered_cosine > 0.999_999);
        assert!((metrics.r2 - 1.0).abs() < 1e-8);
        assert!((metrics.norm_ratio - 1.0).abs() < 1e-6);

        // Verify zero-cost reverse fitting via swap()
        let rev = stats.swap().fit(BridgeMethod::ProcrustesVariance).unwrap();
        let rev_m = rev.evaluate(&ys[60..], &xs[60..], 1.5).unwrap();
        assert!(rev_m.rel_l2 < 1e-8);
    }

    #[test]
    fn test_cross_dimension_semi_orthogonal_and_hub_chaining() {
        let rep = run_synthetic_bridge_demo(16, 32, false, true).unwrap();
        assert!(!rep.geometry.source_sink_collapse_risk);
        assert!(
            rep.procrustes_metrics.centered_cosine > 0.90,
            "procrustes ctr_cos={}",
            rep.procrustes_metrics.centered_cosine
        );
        assert!(
            rep.ridge_metrics.channel_std_corr > 0.95,
            "ridge ChStdR={}",
            rep.ridge_metrics.channel_std_corr
        );
        let hub = rep.hub_chain_metrics.unwrap();
        assert!(
            hub.centered_cosine > 0.90,
            "chained A->Hub->B ctr_cos={}",
            hub.centered_cosine
        );
    }

    #[test]
    fn test_attention_sink_collapse_detected_and_rescued_by_whitened_procrustes() {
        let rep = run_synthetic_bridge_demo(16, 24, true, false).unwrap();
        assert!(
            rep.geometry.source_sink_collapse_risk,
            "expected sink collapse detection, PR_src={}",
            rep.geometry.source_participation_ratio
        );
        assert!(
            rep.geometry.source_participation_ratio < 1.5,
            "PR_src should collapse near ~1.0 under sink spike, got {}",
            rep.geometry.source_participation_ratio
        );
        // Plato's Imprint finding: Spectrally Whitened Procrustes dramatically beats unwhitened Procrustes!
        assert!(
            rep.whitened_metrics.centered_cosine > rep.procrustes_metrics.centered_cosine + 0.25,
            "whitened ctr_cos={} should strongly beat unwhitened={}",
            rep.whitened_metrics.centered_cosine,
            rep.procrustes_metrics.centered_cosine
        );
        assert!(rep.whitened_metrics.centered_cosine > 0.80);
    }

    #[test]
    fn test_rise_scale_verification_and_binary_roundtrip() {
        let mut rng = SplitMix64(99);
        let d_a = 8;
        let d_b = 12;
        let mut stats = SufficientStats::new(d_a, d_b).unwrap();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for _ in 0..48 {
            let x: Vec<f64> = (0..d_a).map(|_| rng.next_normal()).collect();
            let y: Vec<f64> = (0..d_b).map(|j| x[j % d_a] * 1.5 + 0.2).collect();
            xs.push(x);
            ys.push(y);
        }
        stats.update_batch(&xs, &ys).unwrap();
        let bridge = stats.fit(BridgeMethod::ProcrustesVariance).unwrap();

        // In-distribution vector passes RSV
        let (_, ok_verdict) = bridge.project_with_rsv(&xs[0], 1.25).unwrap();
        assert!(ok_verdict.passed);

        // Blown-up out-of-distribution activation is caught by RISE RSV gate!
        let outlier: Vec<f64> = vec![500.0; d_a];
        let (_, bad_verdict) = bridge.project_with_rsv(&outlier, 1.25).unwrap();
        assert!(!bad_verdict.passed);
        assert!(bad_verdict.out_of_range_dims > 0);

        // OPTBRDG1 binary round-trip
        let tmp = std::env::temp_dir().join("loopbridge_test_bridge.optbridge");
        bridge.save_binary(&tmp).unwrap();
        let loaded = LatentBridge::load_binary(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded.d_source, d_a);
        assert_eq!(loaded.d_target, d_b);
        let p1 = bridge.project(&xs[1]).unwrap();
        let p2 = loaded.project(&xs[1]).unwrap();
        let max_diff = p1
            .iter()
            .zip(p2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-5);
    }
}

# Panorama Stitching & DLT Homography Estimation — Report Template

> Fill in your real campus photo details and paste numbers from `results/csv/real_pairs.csv` once you capture your campus photos.

## 1. Problem Statement & Capture Setup
- **Dataset:** Overlapping handheld phone photos of `[Campus Building / Courtyard]` (`data/campus/`), captured by rotating the camera approximately around its optical center with ~35–50% horizontal overlap.
- **Feature Matching (OpenCV):** SIFT (`max_features=3000`) + brute-force $L_2$ matcher with Lowe's ratio test ($\tau = 0.75$).
- **Estimation & Stitching (100% Pure C11):** Householder QR + Golub–Reinsch SVD (`svd`), $\mathbf{A}^T\mathbf{A}$ Cyclic Jacobi (`ata`), and $h_{33}=1$ Moore–Penrose pseudo-inverse (`pinv`), each tested **with** and **without** isotropic Hartley coordinate normalization inside adaptive RANSAC.

---

## 2. Reprojection Error & Conditioning Comparison

### 2.1 Noise Sensitivity (Synthetic Monte Carlo)
![Noise Sensitivity](../results/plots/noise_sensitivity.png)

- **Key observation:** In the noise-free and moderate-noise regimes ($\sigma \le 2$ px), normalized `SVD`, `ATA`, and `PInv` achieve comparable clean-grid RMSE. Under 30% gross outliers, adaptive RANSAC recovers accurate consensus homographies across normalized solvers.

### 2.2 Effect of Hartley Coordinate Normalization Across Scales
![Normalization Across Scales](../results/plots/normalization_scale.png)

- **Key observation:** Scaling coordinates by $S \in [1, 10^4]$ leaves the underlying geometry unchanged, yet causes $\kappa(\mathbf{A})$ of unnormalized DLT to grow like $O(S^2)$. Consequently $\kappa(\mathbf{A}^T\mathbf{A}) = \kappa(\mathbf{A})^2$ hits $10^{16}$ (double-precision breakdown), causing unnormalized `ATA` to fail at $S \ge 1000$, while Hartley-normalized solvers remain invariant ($\kappa(\tilde{\mathbf{A}}) \approx \text{const}$).

### 2.3 Outlier Robustness & $h_{33} \to 0$ Singularity
| Outlier Sweep | $h_{33} \to 0$ Stress & Campus Pair |
| :---: | :---: |
| ![Outliers](../results/plots/outlier_robustness.png) | ![h33 and Real](../results/plots/h33_singularity_and_real.png) |

- **Key observation on $h_{33} = 1$:** As the true $h_{33} \to 0$, fixing $h_{33} = 1$ via pseudo-inverse forces a singularity and explodes in reprojection error, whereas homogeneous nullspace solvers (`SVD` and normalized `ATA`) remain accurate even at $h_{33} = 0$.

---

## 3. Campus Photo Results (`real_pairs.csv`)

| Solver | Hartley Norm | Total Matches | Inliers | Inlier % | Forward RMSE (px) | Symmetric RMSE (px) | $\kappa(\mathbf{A})$ | Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `svd` | Yes | | | | | | | |
| `ata` | Yes | | | | | | | |
| `pinv` | Yes | | | | | | | |
| `svd` | No | | | | | | | |
| `ata` | No | | | | | | | |
| `pinv` | No | | | | | | | |

---

## 4. Stitched Campus Panorama
- Output image: `results/campus_pano.jpg`
- Match visualizations: `results/matches/pair_*.jpg`
- Discussion of seam quality, parallax (any non-planar foreground objects), exposure variation, and solver stability.

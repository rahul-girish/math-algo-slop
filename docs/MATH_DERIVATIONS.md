# Mathematical Derivations: Homography Estimation & Panorama Stitching

This document covers the mathematical foundations behind every C11 module in `src/`. You and your teammates can use it as the specification when rebuilding each module from scratch.

---

## 1. Projective Camera Geometry & Homography

When a camera rotates purely around its optical center $\mathbf{C}$ (zero translation, or equivalently a planar scene), two images $I_1$ and $I_2$ of the same 3D scene are related by an exact $3 \times 3$ projective transformation (homography) $\mathbf{H} \in \mathbb{PGL}(3)$:

$$
\mathbf{x}' \sim \mathbf{H}\mathbf{x}, \qquad
\begin{bmatrix} w x' \\ w y' \\ w \end{bmatrix}
=
\begin{bmatrix}
h_{11} & h_{12} & h_{13} \\
h_{21} & h_{22} & h_{23} \\
h_{31} & h_{32} & h_{33}
\end{bmatrix}
\begin{bmatrix} x \\ y \\ 1 \end{bmatrix},
\qquad w \neq 0.
$$

Specifically, for intrinsic matrices $\mathbf{K}_1, \mathbf{K}_2$ and relative rotation $\mathbf{R}$, $\mathbf{H} = \mathbf{K}_2 \mathbf{R} \mathbf{K}_1^{-1}$. Because homogeneous coordinates are defined up to a non-zero scalar factor, $\mathbf{H}$ has **8 degrees of freedom** (9 entries minus overall scale).

---

## 2. Direct Linear Transform (DLT)

Because $\mathbf{x}' \sim \mathbf{H}\mathbf{x}$ expresses parallelism of two 3-vectors, their cross product vanishes: $\mathbf{x}' \times (\mathbf{H}\mathbf{x}) = \mathbf{0}$. Writing the rows of $\mathbf{H}$ as $\mathbf{h}_1^T, \mathbf{h}_2^T, \mathbf{h}_3^T$ and flattening $\mathbf{h} = [h_{11}, h_{12}, h_{13}, h_{21}, h_{22}, h_{23}, h_{31}, h_{32}, h_{33}]^T \in \mathbb{R}^9$:

$$
\begin{bmatrix}
-\mathbf{x}^T & \mathbf{0}^T & x' \mathbf{x}^T \\
\mathbf{0}^T & -\mathbf{x}^T & y' \mathbf{x}^T
\end{bmatrix} \mathbf{h} = \mathbf{0}.
$$

Each point correspondence $(x_i, y_i) \leftrightarrow (x'_i, y'_i)$ contributes **2 linearly independent equations** (the 3rd cross-product row is a linear combination of the first two). Stacking $n \ge 4$ correspondences yields the $2n \times 9$ homogeneous system:

$$
\mathbf{A}\mathbf{h} = \mathbf{0}.
$$

- Minimum exact solution: $n = 4$ non-collinear correspondences (8 equations, 1D nullspace).
- Overdetermined noisy case ($n > 4$): we seek a non-trivial $\mathbf{h}$ minimizing algebraic residual $\|\mathbf{A}\mathbf{h}\|_2$.

---

## 3. Comparing the Three DLT Solvers

### 3.1 Method 1: Nullvector via SVD (`DLT_SOLVER_SVD`)

We solve the constrained minimization problem:
$$
\min_{\|\mathbf{h}\|_2 = 1} \|\mathbf{A}\mathbf{h}\|_2.
$$
By the Eckart–Young / Courant–Fischer theorem, if $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$ with $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_9 \ge 0$, the exact minimizer is $\mathbf{h} = \mathbf{v}_9$ (last column of $\mathbf{V}$), with minimum algebraic residual $\sigma_9$.

**Why QR + Golub–Reinsch SVD (`linalg_svd_tall_rv`) instead of SVD of $\mathbf{A}^T\mathbf{A}$?**
For tall $2n \times 9$ matrices, Householder QR computes $\mathbf{A} = \mathbf{Q}\mathbf{R}$ ($\mathbf{R} \in \mathbb{R}^{9 \times 9}$ upper triangular) using orthogonal reflections ($\kappa(\mathbf{Q}) = 1$). Then $\mathbf{R}$ has the exact same singular values $\mathbf{\Sigma}$ and right singular vectors $\mathbf{V}$ as $\mathbf{A}$, and our Golub–Reinsch bidiagonal SVD runs on $9 \times 9$ $\mathbf{R}$ **without ever forming $\mathbf{A}^T\mathbf{A}$**. Thus the condition number remains $\kappa(\mathbf{A}) = \sigma_1 / \sigma_8$, never squared.

### 3.2 Method 2: Smallest Eigenvector of $\mathbf{A}^T\mathbf{A}$ (`DLT_SOLVER_ATA`)

Since $\|\mathbf{A}\mathbf{h}\|_2^2 = \mathbf{h}^T (\mathbf{A}^T\mathbf{A}) \mathbf{h}$, minimizing Rayleigh quotient $\mathbf{h}^T \mathbf{M}\mathbf{h}$ over $\|\mathbf{h}\|_2 = 1$ (where $\mathbf{M} = \mathbf{A}^T\mathbf{A} \in \mathbb{R}^{9\times 9}$ is symmetric positive semi-definite) yields the eigenvector $\mathbf{v}_9$ corresponding to the smallest eigenvalue $\lambda_9 = \sigma_9^2$.

We solve $\mathbf{M}\mathbf{V} = \mathbf{V}\mathbf{\Lambda}$ via **Cyclic Jacobi rotations** (`linalg_jacobi_eig`), applying Rutishauser's numerically stable Givens angles across off-diagonal pairs $(p, q)$ until off-diagonal Frobenius mass vanishes.

**The Conditioning Catch:**
Forming $\mathbf{M} = \mathbf{A}^T\mathbf{A}$ squares the condition number:
$$
\kappa(\mathbf{A}^T\mathbf{A}) = \frac{\lambda_1}{\lambda_8} = \left(\frac{\sigma_1}{\sigma_8}\right)^2 = \kappa(\mathbf{A})^2.
$$
In IEEE-754 double precision ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$), if unnormalized pixel coordinates cause $\kappa(\mathbf{A}) \ge 10^8$, then $\kappa(\mathbf{A}^T\mathbf{A}) \ge 10^{16}$: small eigenvalues $\lambda_8, \lambda_9$ are completely swamped by rounding noise from $\lambda_1$, destroying the nullvector!

### 3.3 Method 3: Inhomogeneous Pseudo-Inverse with $h_{33} = 1$ (`DLT_SOLVER_PINV`)

Fixing the gauge $h_{33} = 1$ eliminates the unit-norm constraint and turns $\mathbf{A}\mathbf{h} = \mathbf{0}$ into an inhomogeneous $2n \times 8$ linear least-squares problem:
$$
\mathbf{A}_{:,0:7}\,\mathbf{h}_{0:7} = -\mathbf{A}_{:,8} \quad \Longrightarrow \quad \hat{\mathbf{h}}_{0:7} = \mathbf{A}_{:,0:7}^+\,(-\mathbf{A}_{:,8}).
$$
We compute the Moore–Penrose pseudo-inverse via Householder QR ($\mathbf{A}_{:,0:7} = \mathbf{Q}\mathbf{R}$) + SVD of $\mathbf{R} = \mathbf{U}_R \mathbf{\Sigma} \mathbf{V}_R^T$:
$$
\hat{\mathbf{h}}_{0:7} = \mathbf{V}_R \mathbf{\Sigma}^+ \mathbf{U}_R^T (\mathbf{Q}^T \mathbf{b})_{0:7}.
$$

**Why $h_{33} = 1$ can fail:**
1. **Singularity at $h_{33} \to 0$:** When the true projective scale $h_{33}$ approaches $0$ (large perspective rotation or optical-ray plane crossing the origin), dividing $\mathbf{H}$ by $h_{33}$ drives the other entries toward $\infty$. The $h_{33} = 1$ constraint forces a finite least-squares compromise on a non-existent affine normalization, blowing up reprojection error.
2. **Non-isotropic noise weighting:** Unlike $\|\mathbf{h}\|_2 = 1$, minimizing $\|\mathbf{A}_{:,0:7}\mathbf{h}_{0:7} + \mathbf{b}\|_2$ implicitly assumes all noise lies in the inhomogeneous RHS $\mathbf{b} = [-x', -y', \dots]^T$ while treating the columns of $\mathbf{A}_{:,0:7}$ (which also contain noisy $x, y, x', y'$) as exact.

---

## 4. Hartley Coordinate Normalization

Raw pixel coordinates in phone photos (e.g. $x \in [0, 4000]$, $y \in [0, 3000]$) cause extreme column-scale imbalance in $\mathbf{A}$:
- Columns $0, 1, 3, 4$: $\sim O(10^3)$
- Columns $2, 5$: $-1 \sim O(1)$
- Columns $6, 7$: $x' x \sim O(10^7)$

This yields $\kappa(\mathbf{A}) \sim 10^6\text{–}10^8$, devastating unnormalized $\mathbf{A}^T\mathbf{A}$ and biasing algebraic error toward high-coordinate pixels.

**Hartley's Isotropic Normalization** applies similarity transforms $\mathbf{T}_{\text{src}}, \mathbf{T}_{\text{dst}}$ independently to source and destination points:
1. Compute centroid $(\bar{x}, \bar{y}) = \frac{1}{n}\sum_{i=1}^n (x_i, y_i)$.
2. Compute mean radial distance $\bar{d} = \frac{1}{n}\sum_{i=1}^n \sqrt{(x_i - \bar{x})^2 + (y_i - \bar{y})^2}$.
3. Set scale $s = \sqrt{2} / \bar{d}$ so normalized points have zero mean and mean radius $\sqrt{2}$ (i.e. average coordinates $\sim O(1)$, matching the homogeneous `1` coordinate!):
$$
\mathbf{T} = \begin{bmatrix} s & 0 & -s\bar{x} \\ 0 & s & -s\bar{y} \\ 0 & 0 & 1 \end{bmatrix},
\qquad
\mathbf{T}^{-1} = \begin{bmatrix} 1/s & 0 & \bar{x} \\ 0 & 1/s & \bar{y} \\ 0 & 0 & 1 \end{bmatrix}.
$$
4. Solve $\tilde{\mathbf{H}}$ on $(\tilde{\mathbf{x}}_i, \tilde{\mathbf{x}}'_i)$, then recover the original-pixel homography:
$$
\mathbf{H} = \mathbf{T}_{\text{dst}}^{-1} \, \tilde{\mathbf{H}} \, \mathbf{T}_{\text{src}}.
$$

Result: $\kappa(\tilde{\mathbf{A}})$ drops from $\sim 10^7$ to $\sim 10^1\text{–}10^2$ regardless of image resolution or coordinate scale, making `DLT_SVD` and `DLT_ATA` numerically identical and scale-invariant.

---

## 5. RANSAC (Random Sample Consensus)

Feature matching produces false correspondences (outliers) from repetitive textures like windows or bricks. Inside `ransac.c`:
1. **Minimal 4-point sampling:** Sample 4 distinct pairs using deterministic `xoshiro256**`.
2. **Collinearity guard (`ransac_is_degenerate_quad`):** Reject the sample if any $\binom{4}{3} = 4$ triangle in `src` or `dst` has $|2\cdot\text{Area}| \le 10^{-4}$.
3. **Symmetric Transfer Error:** For each correspondence $(\mathbf{x}_i, \mathbf{x}'_i)$, evaluate:
$$
e_{\text{sym}, i}(\mathbf{H}) = \sqrt{\frac{1}{2}\left(\|\mathbf{x}'_i - \pi(\mathbf{H}\mathbf{x}_i)\|_2^2 + \|\mathbf{x}_i - \pi(\mathbf{H}^{-1}\mathbf{x}'_i)\|_2^2\right)}.
$$
4. **Adaptive stopping:** Given current best inlier fraction $w = n_{\text{inliers}}/n$ and target confidence $p = 0.995$, the iteration cap tightens to:
$$
N = \left\lceil \frac{\log(1 - p)}{\log(1 - w^4)} \right\rceil.
$$
5. **Final least-squares refit:** Re-estimate $\mathbf{H}$ over all consensus inliers using the exact same `(solver, normalize)` configuration.

---

## 6. Multi-Image Chaining, Inverse Warping & Feather Blending

For $K$ ordered overlapping photos $I_0, \dots, I_{K-1}$, we pick the center image $c = \lfloor K/2 \rfloor$ as the reference frame ($\mathbf{H}_{c \to c} = \mathbf{I}_3$) to minimize cumulative projective distortion at the ends:
- Left of center ($k < c$): $\mathbf{H}_{k \to c} = \mathbf{H}_{k+1 \to c}\,\mathbf{H}_{k \to k+1}$
- Right of center ($k > c$): $\mathbf{H}_{k \to c} = \mathbf{H}_{k-1 \to c}\,\mathbf{H}_{k-1 \to k}^{-1}$

To render the panorama without holes, each output canvas pixel $(X, Y)$ is **inverse-mapped** into each source image via $(u, v) = \pi(\mathbf{H}_{k \to c}^{-1}[X + x_0, Y + y_0, 1]^T)$, sampled with **bilinear interpolation**, and blended using a smooth tent weight $w_k(u,v) \propto \min(\text{distance to image border})$ so overlapping seams fade gradually.

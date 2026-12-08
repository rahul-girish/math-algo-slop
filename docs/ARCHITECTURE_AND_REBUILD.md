# Architecture & Teammate Rebuild Guide

This codebase was deliberately structured so you and your teammates can **split the project into clean, independent modules** and rebuild every piece in pure C11 from scratch while validating each module against `tests/test_core.c`.

---

## 1. Module Dependency Graph

```
include/linalg.h  ──▶  src/linalg.c     (QR, Golub-Reinsch SVD, Jacobi Eig, PInv)
        │
        ▼
include/dlt.h     ──▶  src/dlt.c        (Hartley norm, design matrix A, 3 DLT solvers)
        │
        ├──▶ include/ransac.h   ──▶ src/ransac.c     (xoshiro256**, collinearity check, adaptive RANSAC)
        │
        └──▶ include/stitcher.h ──▶ src/stitcher.c   (homography chaining, inverse warp, feather blend)

include/cv_bridge.h ──▶ src/cv_bridge.cpp  (ONLY OpenCV: imread/imwrite, SIFT/ORB matching, synthetic scene)
```

Notice the strict separation:
- `pano_core` (`linalg.c`, `dlt.c`, `ransac.c`, `stitcher.c`) has **zero OpenCV dependency** and compiles as pure C11 (`-std=c11`).
- `test_core` links **only** `pano_core` + `-lm`.

---

## 2. Recommended Split Across 3–4 Teammates

| Teammate | Module(s) Owned | What You Implement From Scratch | How You Verify |
| :--- | :--- | :--- | :--- |
| **Member A** | `src/linalg.c` | `mat_ata`, `mat3_inv`, `linalg_qr_reduce`, `linalg_svd_square`, `linalg_svd_tall_rv`, `linalg_pinv_solve`, `linalg_jacobi_eig` | `test_qr_reduce`, `test_svd_square_and_ill_cond`, `test_jacobi_eig`, `test_pinv_solve` in `test_core` |
| **Member B** | `src/dlt.c` | `dlt_hartley_normalize`, `dlt_build_matrix`, `dlt_estimate_ex` (SVD / ATA / PInv), `dlt_eval_errors` | `test_hartley_norm`, `test_dlt_all_variants` in `test_core` |
| **Member C** | `src/ransac.c` | `ransac_is_degenerate_quad`, adaptive `ransac_estimate_homography`, symmetric transfer error, inlier refit | `test_ransac_40pct_outliers` in `test_core` |
| **Member D** | `src/stitcher.c` (+ `cv_bridge.cpp` integration) | `stitch_chain_homographies`, `stitch_panorama` (corner bounds, inverse warp, bilinear sampling, edge feathering) | `test_stitcher_pure_c` + running `pano_stitch` on campus photos |

*(For a 3-person team, merge Members C and D or pair Member B with `stitcher.c`.)*

---

## 3. Step-by-Step Rebuild Workflow

To practice rebuilding a module manually without breaking the rest of the pipeline:

1. **Keep the header (`include/*.h`) fixed** as the module contract.
2. Back up the reference `.c` file (e.g. `mv src/dlt.c src/dlt.c.ref`) and create a blank `src/dlt.c` with stub functions.
3. Read the matching section in `docs/MATH_DERIVATIONS.md`.
4. Implement one function at a time, compiling and running:
   ```bash
   cmake --build build -j && ./build/test_core
   ```
5. Once `test_core` passes all checks, run the full benchmark & stitcher to compare your implementation's plots and stitched panorama against the reference!

---

## 4. Key Implementation Invariants to Watch When Rebuilding

1. **Never compute `DLT_SOLVER_SVD` via $\mathbf{A}^T\mathbf{A}$:** Always pass $\mathbf{A}$ through Householder QR (`linalg_qr_reduce`) and then SVD of $\mathbf{R}$. If you accidentally pass $\mathbf{A}^T\mathbf{A}$, the `scale_sweep.csv` experiment will expose it immediately at $S \ge 1000$.
2. **Row vs. column storage:** All matrices in `linalg.c` are **row-major**, and eigenvectors/singular vectors in `U`, `V`, `evecs` are stored as **columns** (`M[row * n + col]`).
3. **Homography scale & sign:** $\mathbf{H}$ and $-\mathbf{H}$ represent the exact same projective transform. Use `dlt_homography_matrix_err` (Frobenius-normalized, sign-aligned) rather than naive entrywise subtraction when comparing matrices.
4. **Degenerate $w \le 0$ in warping:** Always check `denom = H_inv[6]*wx + H_inv[7]*wy + H_inv[8] > 1e-6` during inverse warping to prevent "wrap-around" artifacts from points behind the camera plane.

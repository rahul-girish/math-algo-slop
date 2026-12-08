# Panorama Stitching & DLT Homography Estimation (Pure C11 Core)

A low-level **C11** implementation of projective homography estimation, Direct Linear Transform (DLT) solvers, Hartley coordinate normalization, adaptive RANSAC, and multi-image bilinear feather-blended panorama stitching — with OpenCV C++17 isolated strictly to image I/O and SIFT/ORB feature matching.

## Implemented Solvers (All Inside Adaptive RANSAC)
1. **`svd` (`DLT_SOLVER_SVD`)**: Homogeneous nullvector of $\mathbf{A}$ via Householder QR ($\mathbf{A}=\mathbf{Q}\mathbf{R}$) + Golub–Reinsch bidiagonal SVD of $\mathbf{R}$ (never forms $\mathbf{A}^T\mathbf{A}$, preserving $\kappa(\mathbf{A})$).
2. **`ata` (`DLT_SOLVER_ATA`)**: Smallest eigenvector of $\mathbf{A}^T\mathbf{A}$ via Cyclic Jacobi eigensolver (demonstrates $\kappa(\mathbf{A}^T\mathbf{A}) = \kappa(\mathbf{A})^2$ precision loss without normalization).
3. **`pinv` (`DLT_SOLVER_PINV`)**: Inhomogeneous $h_{33}=1$ least-squares via Moore–Penrose pseudo-inverse (demonstrates $h_{33} \to 0$ singularity and scale non-invariance).

Each solver supports `--norm 1` (isotropic Hartley normalization) and `--norm 0` (raw pixel coordinates).

---

## Quick Start

### 1. Build & Run Pure-C Unit Tests
```bash
make test
```
*(Or manually: `cmake -B build && cmake --build build -j && ./build/test_core`)*

### 2. Generate Synthetic Campus Photos, Benchmark & Plots
```bash
make plots
make stitch-synthetic
```
This runs:
- `./build/pano_bench --gen-synthetic data/synthetic_campus` (generates `cam_0.jpg`, `cam_1.jpg`, `cam_2.jpg`, `ground_truth.txt`)
- `./build/pano_bench --out-dir results/csv --real data/synthetic_campus/cam_0.jpg data/synthetic_campus/cam_1.jpg`
- `python3 scripts/plot_results.py` -> outputs 4 comparison plots in `results/plots/`
- `./build/pano_stitch ...` -> outputs `results/synthetic_campus_pano.jpg` and match visualizations in `results/matches/`

### 3. Run on Your Own Campus Photos
Place overlapping phone photos in `data/campus/` (see [data/campus/README.md](data/campus/README.md)), then run:
```bash
mkdir -p results/matches results/csv results/plots
./build/pano_stitch data/campus/1.jpg data/campus/2.jpg data/campus/3.jpg \
    -o results/campus_pano.jpg --solver svd --norm 1 --matches-dir results/matches

./build/pano_bench --out-dir results/csv --real data/campus/1.jpg data/campus/2.jpg
MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_results.py --csv-dir results/csv --out-dir results/plots
```

---

## Documentation for Rebuilding & Learning
- [Math Derivations](docs/MATH_DERIVATIONS.md) — full derivations of DLT, SVD vs $\mathbf{A}^T\mathbf{A}$, $h_{33}=1$ failure modes, Hartley normalization, RANSAC, and feather warping.
- [Architecture & Teammate Rebuild Guide](docs/ARCHITECTURE_AND_REBUILD.md) — clean 3–4 person module split and rebuild-from-scratch checklist against `test_core`.
- [Report Template](docs/REPORT_TEMPLATE.md) — structured lab/project report ready for your campus photo results.

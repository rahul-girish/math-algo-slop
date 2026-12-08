#include "dlt.h"
#include "linalg.h"
#include "ransac.h"
#include "stitcher.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                      \
    } while (0)

typedef struct { uint64_t s; } TestRng;
static double trng_u(TestRng *r) {
    r->s = r->s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(r->s >> 11) * (1.0 / 9007199254740992.0);
}
static double trng_gauss(TestRng *r, double sigma) {
    double u1 = trng_u(r);
    double u2 = trng_u(r);
    if (u1 < 1e-15) u1 = 1e-15;
    return sigma * sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void test_qr_reduce(void) {
    TestRng rng = {11111ULL};
    const int m = 20, n = 9;
    double A[20 * 9];
    for (int i = 0; i < m * n; ++i) A[i] = 2.0 * trng_u(&rng) - 1.0;

    double R[9 * 9];
    CHECK(linalg_qr_reduce(m, n, A, R, NULL), "QR reduce returns true");

    /* Check upper triangularity and A^T A == R^T R */
    double lower_err = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            lower_err += fabs(R[i * n + j]);
        }
    }
    CHECK(lower_err < 1e-14, "QR factor R is strictly upper triangular");

    double ata[81], rtr[81];
    mat_ata(m, n, A, ata);
    mat_ata(n, n, R, rtr);
    double diff[81];
    for (int i = 0; i < 81; ++i) diff[i] = ata[i] - rtr[i];
    CHECK(mat_frobenius_norm(9, 9, diff) < 1e-12, "A^T A matches R^T R");
}

static void test_svd_square_and_ill_cond(void) {
    TestRng rng = {22222ULL};
    const int n = 9;
    double A[81], U[81], S[9], V[81];
    for (int i = 0; i < 81; ++i) A[i] = 2.0 * trng_u(&rng) - 1.0;

    CHECK(linalg_svd_square(n, A, U, S, V), "SVD square converges");

    /* Check descending singular values */
    int sorted = 1;
    for (int i = 0; i < n - 1; ++i) {
        if (S[i] < S[i + 1] || S[i + 1] < 0.0) sorted = 0;
    }
    CHECK(sorted, "Singular values non-negative and sorted descending");

    /* Check U^T U = I and V^T V = I */
    double utu[81], vtv[81];
    mat_ata(n, n, U, utu);
    mat_ata(n, n, V, vtv);
    for (int i = 0; i < n; ++i) {
        utu[i * n + i] -= 1.0;
        vtv[i * n + i] -= 1.0;
    }
    CHECK(mat_frobenius_norm(n, n, utu) < 1e-12, "U is orthogonal");
    CHECK(mat_frobenius_norm(n, n, vtv) < 1e-12, "V is orthogonal");

    /* Check A == U * diag(S) * V^T */
    double US[81], VT[81], recon[81], err[81];
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            US[r * n + c] = U[r * n + c] * S[c];
        }
    }
    mat_transpose(n, n, V, VT);
    mat_mul(n, n, n, US, VT, recon);
    for (int i = 0; i < 81; ++i) err[i] = A[i] - recon[i];
    CHECK(mat_frobenius_norm(n, n, err) < 1e-11, "SVD reconstruction error < 1e-11");

    /* Severely ill-conditioned tall matrix (kappa = 1e9): QR+SVD recovers sigma_min */
    const int m = 16, nc = 6;
    double Q1[16 * 16], Q2[36];
    for (int i = 0; i < 16 * 16; ++i) Q1[i] = (i / 16 == i % 16) ? 1.0 : 0.0;
    for (int i = 0; i < 36; ++i) Q2[i] = (i / 6 == i % 6) ? 1.0 : 0.0;
    /* Apply deterministic orthogonal Givens rotations to build non-trivial U0 (16x6) and V0 (6x6) */
    for (int k = 0; k < 15; ++k) {
        double ang = 0.37 * (k + 1);
        double c = cos(ang), s = sin(ang);
        for (int r = 0; r < 16; ++r) {
            double x = Q1[r * 16 + k], y = Q1[r * 16 + k + 1];
            Q1[r * 16 + k] = c * x + s * y;
            Q1[r * 16 + k + 1] = -s * x + c * y;
        }
    }
    for (int k = 0; k < 5; ++k) {
        double ang = 0.61 * (k + 1);
        double c = cos(ang), s = sin(ang);
        for (int r = 0; r < 6; ++r) {
            double x = Q2[r * 6 + k], y = Q2[r * 6 + k + 1];
            Q2[r * 6 + k] = c * x + s * y;
            Q2[r * 6 + k + 1] = -s * x + c * y;
        }
    }
    const double s_true[6] = {1.0, 1e-1, 1e-2, 1e-4, 1e-7, 1e-9};
    double A_ill[16 * 6];
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < nc; ++c) {
            double val = 0.0;
            for (int k = 0; k < nc; ++k) {
                val += Q1[r * 16 + k] * s_true[k] * Q2[c * 6 + k];
            }
            A_ill[r * nc + c] = val;
        }
    }
    double S_ill[6], V_ill[36];
    CHECK(linalg_svd_tall_rv(m, nc, A_ill, S_ill, V_ill), "Tall SVD on kappa=1e9 succeeds");
    double rel_smin = fabs(S_ill[5] - 1e-9) / 1e-9;
    CHECK(rel_smin < 1e-5, "QR+SVD recovers kappa=1e9 smallest singular value accurately");

    /* Contrast with A^T A losing precision at kappa^2 = 1e18 (> 1/DBL_EPSILON) */
    double M_ill[36], evals_ill[6], evecs_ill[36];
    mat_ata(m, nc, A_ill, M_ill);
    linalg_jacobi_eig(nc, M_ill, evals_ill, evecs_ill);
    CHECK(fabs(evals_ill[5] - 1e-18) / 1e-18 > 1e-1 || evals_ill[5] <= 0.0,
          "Normal matrix A^T A degrades at kappa=1e9 (kappa^2 = 1e18)");
}

static void test_jacobi_eig(void) {
    TestRng rng = {33333ULL};
    double A[16 * 9];
    for (int i = 0; i < 16 * 9; ++i) A[i] = 2.0 * trng_u(&rng) - 1.0;

    double M[81], evals[9], evecs[81];
    mat_ata(16, 9, A, M);
    CHECK(linalg_jacobi_eig(9, M, evals, evecs), "Jacobi eigensolver converges");

    /* Check M * V == V * diag(evals) */
    double MV[81], VL[81], err[81];
    mat_mul(9, 9, 9, M, evecs, MV);
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            VL[r * 9 + c] = evecs[r * 9 + c] * evals[c];
        }
    }
    for (int i = 0; i < 81; ++i) err[i] = MV[i] - VL[i];
    CHECK(mat_frobenius_norm(9, 9, err) < 1e-11, "Jacobi eigenpair residual < 1e-11");
}

static void test_pinv_solve(void) {
    TestRng rng = {44444ULL};
    const int m = 16, n = 8;
    double A[16 * 8], b[16], x[8];
    for (int i = 0; i < m * n; ++i) A[i] = 2.0 * trng_u(&rng) - 1.0;
    for (int i = 0; i < m; ++i) b[i] = 2.0 * trng_u(&rng) - 1.0;

    double cond = 0.0;
    CHECK(linalg_pinv_solve(m, n, A, b, x, &cond), "Pseudo-inverse solve succeeds");

    /* Normal equations residual A^T (A x - b) == 0 */
    double Ax[16], r[16], atr[8], AT[8 * 16];
    mat_vec_mul(m, n, A, x, Ax);
    for (int i = 0; i < m; ++i) r[i] = Ax[i] - b[i];
    mat_transpose(m, n, A, AT);
    mat_vec_mul(n, m, AT, r, atr);
    CHECK(mat_frobenius_norm(n, 1, atr) < 1e-11, "Pseudo-inverse normal residual < 1e-11");
}

static void test_hartley_norm(void) {
    Point2D pts[8] = {
        {120, 45}, {450, 90}, {820, 310}, {210, 620},
        {640, 540}, {330, 180}, {710, 120}, {505, 410}
    };
    Point2D norm[8];
    double T[9], T_inv[9];
    CHECK(dlt_hartley_normalize(pts, 8, norm, T, T_inv), "Hartley norm succeeds");

    double mx = 0.0, my = 0.0, mr = 0.0;
    for (int i = 0; i < 8; ++i) {
        mx += norm[i].x;
        my += norm[i].y;
        mr += hypot(norm[i].x, norm[i].y);
    }
    mx /= 8.0; my /= 8.0; mr /= 8.0;
    CHECK(hypot(mx, my) < 1e-12, "Hartley normalized centroid is (0, 0)");
    CHECK(fabs(mr - sqrt(2.0)) < 1e-12, "Hartley normalized mean distance is sqrt(2)");

    double prod[9];
    mat3_mul(T_inv, T, prod);
    for (int i = 0; i < 3; ++i) prod[i * 3 + i] -= 1.0;
    CHECK(mat_frobenius_norm(3, 3, prod) < 1e-12, "T_inv * T == I");
}

static void test_dlt_all_variants(void) {
    const double H_gt[9] = {
        0.92, -0.08, 185.0,
        0.07,  0.95,  45.0,
        1.8e-4, -1.1e-4, 1.0
    };
    TestRng rng = {55555ULL};
    MatchPair pairs[40];
    for (int i = 0; i < 40; ++i) {
        pairs[i].src.x = 100.0 + 700.0 * trng_u(&rng);
        pairs[i].src.y = 80.0 + 600.0 * trng_u(&rng);
        mat3_apply_point(H_gt, pairs[i].src.x, pairs[i].src.y,
                         &pairs[i].dst.x, &pairs[i].dst.y);
    }

    const DltSolverType solvers[3] = {DLT_SOLVER_SVD, DLT_SOLVER_ATA, DLT_SOLVER_PINV};
    for (int s = 0; s < 3; ++s) {
        for (int norm = 0; norm <= 1; ++norm) {
            DltResult res;
            CHECK(dlt_estimate(pairs, 40, solvers[s], norm, &res), "Clean DLT estimate succeeds");
            double merr = dlt_homography_matrix_err(res.H, H_gt);
            ErrorStats stats;
            dlt_eval_errors(res.H, pairs, 40, &stats);
            CHECK(merr < 1e-9, "Clean DLT matrix error < 1e-9");
            CHECK(stats.sym_rmse < 1e-8, "Clean DLT symmetric RMSE < 1e-8");
        }
    }
}

static void test_ransac_40pct_outliers(void) {
    const double H_gt[9] = {
        0.94, -0.05, 160.0,
        0.06,  0.96,  35.0,
        1.5e-4, -9.0e-5, 1.0
    };
    TestRng rng = {66666ULL};
    const int n = 150;
    const int n_in = 90; /* 40% outliers */
    MatchPair pairs[150];
    for (int i = 0; i < n; ++i) {
        pairs[i].src.x = 120.0 + 720.0 * trng_u(&rng);
        pairs[i].src.y =  80.0 + 600.0 * trng_u(&rng);
        if (i < n_in) {
            double dx = 0.0, dy = 0.0;
            mat3_apply_point(H_gt, pairs[i].src.x, pairs[i].src.y, &dx, &dy);
            pairs[i].dst.x = dx + trng_gauss(&rng, 0.5);
            pairs[i].dst.y = dy + trng_gauss(&rng, 0.5);
        } else {
            pairs[i].dst.x = 120.0 + 720.0 * trng_u(&rng);
            pairs[i].dst.y =  80.0 + 600.0 * trng_u(&rng);
        }
    }

    const DltSolverType solvers[3] = {DLT_SOLVER_SVD, DLT_SOLVER_ATA, DLT_SOLVER_PINV};
    for (int s = 0; s < 3; ++s) {
        RansacConfig cfg = ransac_default_config(solvers[s], 1);
        cfg.inlier_thresh_px = 3.0;
        cfg.max_iters = 2000;
        RansacResult res;
        CHECK(ransac_estimate_homography(pairs, n, &cfg, &res) && res.success,
              "RANSAC with 40% outliers succeeds");

        int tp = 0;
        for (int i = 0; i < n_in; ++i) {
            if (res.inlier_mask[i]) ++tp;
        }
        CHECK((double)tp / (double)n_in >= 0.95, "RANSAC inlier recall >= 95%");
        CHECK(res.inlier_stats.sym_rmse < 2.0, "RANSAC inlier symmetric RMSE < 2.0 px");
        ransac_free_result(&res);
    }
}

static void test_stitcher_pure_c(void) {
    ImageRGB imgs[2];
    const int w = 64, h = 64;
    for (int k = 0; k < 2; ++k) {
        imgs[k].width = w;
        imgs[k].height = h;
        imgs[k].channels = 3;
        imgs[k].data = (uint8_t *)malloc((size_t)(w * h * 3));
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                /* Consistent pattern shifted by +24 px in x for image 1 */
                int gx = x + k * 24;
                uint8_t v = (uint8_t)(((gx / 8 + y / 8) % 2) ? 200 : 60);
                imgs[k].data[(y * w + x) * 3 + 0] = v;
                imgs[k].data[(y * w + x) * 3 + 1] = v;
                imgs[k].data[(y * w + x) * 3 + 2] = v;
            }
        }
    }

    /* H_{0 -> 1}: x_1 = x_0 - 24, y_1 = y_0 */
    const double H_pair[9] = {
        1.0, 0.0, -24.0,
        0.0, 1.0,   0.0,
        0.0, 0.0,   1.0
    };
    double H_to_ref[18];
    CHECK(stitch_chain_homographies(H_pair, 2, H_to_ref), "Chain homographies succeeds");

    ImageRGB pano;
    CHECK(stitch_panorama(imgs, H_to_ref, 2, 1024, &pano), "Pure C stitcher succeeds");
    CHECK(pano.width == 88 && pano.height == 64, "Stitched panorama has expected 88x64 dimensions");

    free(pano.data);
    free(imgs[0].data);
    free(imgs[1].data);
}

int main(void) {
    test_qr_reduce();
    test_svd_square_and_ill_cond();
    test_jacobi_eig();
    test_pinv_solve();
    test_hartley_norm();
    test_dlt_all_variants();
    test_ransac_40pct_outliers();
    test_stitcher_pure_c();

    printf("[test_core] Passed: %d, Failed: %d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

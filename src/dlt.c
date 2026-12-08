#include "dlt.h"
#include "linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

const char *dlt_solver_name(DltSolverType solver) {
    switch (solver) {
        case DLT_SOLVER_SVD:  return "svd";
        case DLT_SOLVER_ATA:  return "ata";
        case DLT_SOLVER_PINV: return "pinv";
        default:              return "unknown";
    }
}

bool dlt_hartley_normalize(const Point2D *pts, int n, Point2D *norm_pts,
                           double T[9], double T_inv[9]) {
    if (!pts || n <= 0 || !T || !T_inv) {
        return false;
    }

    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; ++i) {
        mx += pts[i].x;
        my += pts[i].y;
    }
    mx /= (double)n;
    my /= (double)n;

    double mean_dist = 0.0;
    for (int i = 0; i < n; ++i) {
        const double dx = pts[i].x - mx;
        const double dy = pts[i].y - my;
        mean_dist += hypot(dx, dy);
    }
    mean_dist /= (double)n;

    if (!isfinite(mean_dist) || mean_dist <= 1e-12) {
        return false;
    }

    const double s = sqrt(2.0) / mean_dist;
    const double inv_s = mean_dist / sqrt(2.0);

    T[0] = s;   T[1] = 0.0; T[2] = -s * mx;
    T[3] = 0.0; T[4] = s;   T[5] = -s * my;
    T[6] = 0.0; T[7] = 0.0; T[8] = 1.0;

    T_inv[0] = inv_s; T_inv[1] = 0.0;   T_inv[2] = mx;
    T_inv[3] = 0.0;   T_inv[4] = inv_s; T_inv[5] = my;
    T_inv[6] = 0.0;   T_inv[7] = 0.0;   T_inv[8] = 1.0;

    if (norm_pts) {
        for (int i = 0; i < n; ++i) {
            norm_pts[i].x = s * (pts[i].x - mx);
            norm_pts[i].y = s * (pts[i].y - my);
        }
    }
    return true;
}

void dlt_build_matrix(const MatchPair *pairs, int n, double *A) {
    for (int i = 0; i < n; ++i) {
        const double x  = pairs[i].src.x;
        const double y  = pairs[i].src.y;
        const double xp = pairs[i].dst.x;
        const double yp = pairs[i].dst.y;

        double *r0 = &A[(2 * i) * 9];
        double *r1 = &A[(2 * i + 1) * 9];

        r0[0] = -x;  r0[1] = -y;  r0[2] = -1.0;
        r0[3] = 0.0; r0[4] = 0.0; r0[5] = 0.0;
        r0[6] = xp * x; r0[7] = xp * y; r0[8] = xp;

        r1[0] = 0.0; r1[1] = 0.0; r1[2] = 0.0;
        r1[3] = -x;  r1[4] = -y;  r1[5] = -1.0;
        r1[6] = yp * x; r1[7] = yp * y; r1[8] = yp;
    }
}

bool dlt_estimate(const MatchPair *pairs, int n, DltSolverType solver,
                  int normalize, DltResult *out) {
    return dlt_estimate_ex(pairs, n, solver, normalize, 1, out);
}

bool dlt_estimate_ex(const MatchPair *pairs, int n, DltSolverType solver,
                     int normalize, int compute_cond, DltResult *out) {
    if (!out) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->cond_A = INFINITY;
    out->cond_ATA = INFINITY;
    out->success = 0;

    if (!pairs || n < 4) {
        return false;
    }

    MatchPair stack_pairs[64];
    MatchPair *work_pairs = stack_pairs;
    int allocated_pairs = 0;
    if (n > 64) {
        work_pairs = (MatchPair *)malloc((size_t)n * sizeof(MatchPair));
        if (!work_pairs) {
            return false;
        }
        allocated_pairs = 1;
    }

    double T_src[9], T_src_inv[9];
    double T_dst[9], T_dst_inv[9];
    if (normalize) {
        Point2D stack_pts[64];
        Point2D stack_norm[64];
        Point2D *pts_tmp = stack_pts;
        Point2D *norm_tmp = stack_norm;
        if (n > 64) {
            pts_tmp = (Point2D *)malloc((size_t)n * sizeof(Point2D));
            norm_tmp = (Point2D *)malloc((size_t)n * sizeof(Point2D));
            if (!pts_tmp || !norm_tmp) {
                free(pts_tmp);
                free(norm_tmp);
                if (allocated_pairs) free(work_pairs);
                return false;
            }
        }

        for (int i = 0; i < n; ++i) pts_tmp[i] = pairs[i].src;
        if (!dlt_hartley_normalize(pts_tmp, n, norm_tmp, T_src, T_src_inv)) {
            if (n > 64) { free(pts_tmp); free(norm_tmp); }
            if (allocated_pairs) free(work_pairs);
            return false;
        }
        for (int i = 0; i < n; ++i) work_pairs[i].src = norm_tmp[i];

        for (int i = 0; i < n; ++i) pts_tmp[i] = pairs[i].dst;
        if (!dlt_hartley_normalize(pts_tmp, n, norm_tmp, T_dst, T_dst_inv)) {
            if (n > 64) { free(pts_tmp); free(norm_tmp); }
            if (allocated_pairs) free(work_pairs);
            return false;
        }
        for (int i = 0; i < n; ++i) work_pairs[i].dst = norm_tmp[i];

        if (n > 64) {
            free(pts_tmp);
            free(norm_tmp);
        }
    } else {
        memcpy(work_pairs, pairs, (size_t)n * sizeof(MatchPair));
    }

    const int rows = 2 * n;
    double stack_A[128 * 9];
    double *A = stack_A;
    int allocated_A = 0;
    if (n > 64) {
        A = (double *)malloc((size_t)(rows * 9) * sizeof(double));
        if (!A) {
            if (allocated_pairs) free(work_pairs);
            return false;
        }
        allocated_A = 1;
    }

    dlt_build_matrix(work_pairs, n, A);

    double h[9] = {0};
    int solved = 0;

    if (solver == DLT_SOLVER_SVD) {
        double S[9];
        double V[81];
        if (linalg_svd_tall_rv(rows, 9, A, S, V)) {
            for (int r = 0; r < 9; ++r) {
                h[r] = V[r * 9 + 8];
            }
            if (compute_cond) {
                out->cond_A = (S[7] > 0.0) ? (S[0] / S[7]) : INFINITY;
                out->cond_ATA = out->cond_A * out->cond_A;
            }
            solved = 1;
        }
    } else if (solver == DLT_SOLVER_ATA) {
        double M[81];
        double evals[9];
        double evecs[81];
        mat_ata(rows, 9, A, M);
        if (linalg_jacobi_eig(9, M, evals, evecs)) {
            for (int r = 0; r < 9; ++r) {
                h[r] = evecs[r * 9 + 8];
            }
            if (compute_cond) {
                if (evals[7] > 0.0 && evals[0] > 0.0) {
                    out->cond_ATA = evals[0] / evals[7];
                    out->cond_A = sqrt(out->cond_ATA);
                } else {
                    /* Fallback to exact QR+SVD cond_A if A^T A underflowed */
                    double S[9], V[81];
                    if (linalg_svd_tall_rv(rows, 9, A, S, V)) {
                        out->cond_A = (S[7] > 0.0) ? (S[0] / S[7]) : INFINITY;
                        out->cond_ATA = out->cond_A * out->cond_A;
                    }
                }
            }
            solved = 1;
        }
    } else if (solver == DLT_SOLVER_PINV) {
        double stack_A8[128 * 8];
        double stack_b[128];
        double *A8 = stack_A8;
        double *b  = stack_b;
        int allocated_8 = 0;
        if (n > 64) {
            A8 = (double *)malloc((size_t)(rows * 8) * sizeof(double));
            b  = (double *)malloc((size_t)rows * sizeof(double));
            if (!A8 || !b) {
                free(A8);
                free(b);
                if (allocated_A) free(A);
                if (allocated_pairs) free(work_pairs);
                return false;
            }
            allocated_8 = 1;
        }
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 8; ++c) {
                A8[r * 8 + c] = A[r * 9 + c];
            }
            b[r] = -A[r * 9 + 8];
        }
        double h8[8] = {0};
        double cond8 = INFINITY;
        if (linalg_pinv_solve(rows, 8, A8, b, h8, compute_cond ? &cond8 : NULL)) {
            for (int c = 0; c < 8; ++c) h[c] = h8[c];
            h[8] = 1.0;
            if (compute_cond) {
                out->cond_A = cond8;
                out->cond_ATA = cond8 * cond8;
            }
            solved = 1;
        }
        if (allocated_8) {
            free(A8);
            free(b);
        }
    }

    if (allocated_A) free(A);
    if (allocated_pairs) free(work_pairs);

    if (!solved) {
        return false;
    }

    if (normalize) {
        double tmp[9];
        mat3_mul(T_dst_inv, h, tmp);
        mat3_mul(tmp, T_src, h);
    }

    /* Validate finiteness and canonicalize scale */
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(h[i])) {
            return false;
        }
    }
    const double fnorm = mat_frobenius_norm(3, 3, h);
    if (!isfinite(fnorm) || fnorm <= 1e-15) {
        return false;
    }

    if (fabs(h[8]) > 1e-12) {
        const double inv_h8 = 1.0 / h[8];
        for (int i = 0; i < 9; ++i) {
            h[i] *= inv_h8;
        }
    } else {
        const double inv_f = 1.0 / fnorm;
        for (int i = 0; i < 9; ++i) {
            h[i] *= inv_f;
        }
    }

    for (int i = 0; i < 9; ++i) {
        if (!isfinite(h[i])) {
            return false;
        }
    }

    memcpy(out->H, h, 9 * sizeof(double));
    out->success = 1;
    return true;
}

static int cmp_double(const void *a, const void *b) {
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da > db) - (da < db);
}

bool dlt_eval_errors(const double H[9], const MatchPair *pairs, int n, ErrorStats *stats) {
    if (!H || !pairs || n <= 0 || !stats) {
        return false;
    }
    memset(stats, 0, sizeof(*stats));

    double H_inv[9];
    const bool has_inv = mat3_inv(H, H_inv);

    double stack_errs[256];
    double *errs = stack_errs;
    int allocated = 0;
    if (n > 256) {
        errs = (double *)malloc((size_t)n * sizeof(double));
        if (!errs) return false;
        allocated = 1;
    }

    double sum_fwd_sq = 0.0;
    double sum_sym_sq = 0.0;
    double max_e = 0.0;

    for (int i = 0; i < n; ++i) {
        double px = 0.0, py = 0.0;
        double fwd_sq = 1e12;
        if (mat3_apply_point(H, pairs[i].src.x, pairs[i].src.y, &px, &py)) {
            const double dx = px - pairs[i].dst.x;
            const double dy = py - pairs[i].dst.y;
            fwd_sq = dx * dx + dy * dy;
        }

        double sym_sq = fwd_sq;
        if (has_inv) {
            double bx = 0.0, by = 0.0;
            double bwd_sq = 1e12;
            if (mat3_apply_point(H_inv, pairs[i].dst.x, pairs[i].dst.y, &bx, &by)) {
                const double dx = bx - pairs[i].src.x;
                const double dy = by - pairs[i].src.y;
                bwd_sq = dx * dx + dy * dy;
            }
            sym_sq = 0.5 * (fwd_sq + bwd_sq);
        }

        sum_fwd_sq += fwd_sq;
        sum_sym_sq += sym_sq;

        const double e = sqrt(sym_sq);
        errs[i] = e;
        if (e > max_e) max_e = e;
    }

    qsort(errs, (size_t)n, sizeof(double), cmp_double);

    stats->fwd_rmse = sqrt(sum_fwd_sq / (double)n);
    stats->sym_rmse = sqrt(sum_sym_sq / (double)n);
    stats->median_err = (n % 2 == 1)
        ? errs[n / 2]
        : 0.5 * (errs[n / 2 - 1] + errs[n / 2]);
    const int p95_idx = (int)((double)(n - 1) * 0.95);
    stats->p95_err = errs[p95_idx];
    stats->max_err = max_e;

    if (allocated) free(errs);
    return true;
}

double dlt_homography_matrix_err(const double H_est[9], const double H_gt[9]) {
    const double n_est = mat_frobenius_norm(3, 3, H_est);
    const double n_gt  = mat_frobenius_norm(3, 3, H_gt);
    if (n_est <= 1e-15 || n_gt <= 1e-15 || !isfinite(n_est) || !isfinite(n_gt)) {
        return INFINITY;
    }
    double diff_pos = 0.0;
    double diff_neg = 0.0;
    for (int i = 0; i < 9; ++i) {
        const double a = H_est[i] / n_est;
        const double b = H_gt[i] / n_gt;
        const double dp = a - b;
        const double dn = a + b;
        diff_pos += dp * dp;
        diff_neg += dn * dn;
    }
    return sqrt(diff_pos < diff_neg ? diff_pos : diff_neg);
}

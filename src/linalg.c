#include "linalg.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- Basic matrix operations ---- */

void mat_mul(int m, int k, int p, const double *A, const double *B, double *C) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < p; ++j) {
            double sum = 0.0;
            for (int r = 0; r < k; ++r) {
                sum += A[i * k + r] * B[r * p + j];
            }
            C[i * p + j] = sum;
        }
    }
}

void mat_transpose(int m, int n, const double *A, double *AT) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            AT[j * m + i] = A[i * n + j];
        }
    }
}

void mat_ata(int m, int n, const double *A, double *M) {
    memset(M, 0, (size_t)(n * n) * sizeof(double));
    for (int r = 0; r < m; ++r) {
        const double *row = &A[r * n];
        for (int i = 0; i < n; ++i) {
            const double a_ri = row[i];
            for (int j = i; j < n; ++j) {
                M[i * n + j] += a_ri * row[j];
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            M[i * n + j] = M[j * n + i];
        }
    }
}

void mat_vec_mul(int m, int n, const double *A, const double *x, double *y) {
    for (int i = 0; i < m; ++i) {
        double sum = 0.0;
        const double *row = &A[i * n];
        for (int j = 0; j < n; ++j) {
            sum += row[j] * x[j];
        }
        y[i] = sum;
    }
}

double mat_frobenius_norm(int m, int n, const double *A) {
    double scale = 0.0;
    double ssq = 1.0;
    const int total = m * n;
    for (int i = 0; i < total; ++i) {
        const double abs_val = fabs(A[i]);
        if (abs_val > 0.0) {
            if (scale < abs_val) {
                const double ratio = scale / abs_val;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = abs_val;
            } else {
                const double ratio = abs_val / scale;
                ssq += ratio * ratio;
            }
        }
    }
    return scale * sqrt(ssq);
}

/* ---- Exact 3x3 helpers ---- */

void mat3_mul(const double A[9], const double B[9], double C[9]) {
    double tmp[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            tmp[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j]
                           + A[i * 3 + 1] * B[1 * 3 + j]
                           + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
    memcpy(C, tmp, 9 * sizeof(double));
}

double mat3_det(const double A[9]) {
    return A[0] * (A[4] * A[8] - A[5] * A[7])
         - A[1] * (A[3] * A[8] - A[5] * A[6])
         + A[2] * (A[3] * A[7] - A[4] * A[6]);
}

bool mat3_inv(const double A[9], double A_inv[9]) {
    const double c00 =  (A[4] * A[8] - A[5] * A[7]);
    const double c01 = -(A[3] * A[8] - A[5] * A[6]);
    const double c02 =  (A[3] * A[7] - A[4] * A[6]);

    const double det = A[0] * c00 + A[1] * c01 + A[2] * c02;
    if (!isfinite(det) || fabs(det) <= 1e-15) {
        return false;
    }

    const double inv_det = 1.0 / det;
    double tmp[9];
    tmp[0] = c00 * inv_det;
    tmp[1] = -(A[1] * A[8] - A[2] * A[7]) * inv_det;
    tmp[2] =  (A[1] * A[5] - A[2] * A[4]) * inv_det;

    tmp[3] = c01 * inv_det;
    tmp[4] =  (A[0] * A[8] - A[2] * A[6]) * inv_det;
    tmp[5] = -(A[0] * A[5] - A[2] * A[3]) * inv_det;

    tmp[6] = c02 * inv_det;
    tmp[7] = -(A[0] * A[7] - A[1] * A[6]) * inv_det;
    tmp[8] =  (A[0] * A[4] - A[1] * A[3]) * inv_det;

    memcpy(A_inv, tmp, 9 * sizeof(double));
    return true;
}

bool mat3_apply_point(const double H[9], double x, double y, double *out_x, double *out_y) {
    const double w = H[6] * x + H[7] * y + H[8];
    if (!isfinite(w) || fabs(w) <= 1e-12) {
        return false;
    }
    const double px = (H[0] * x + H[1] * y + H[2]) / w;
    const double py = (H[3] * x + H[4] * y + H[5]) / w;
    if (!isfinite(px) || !isfinite(py)) {
        return false;
    }
    *out_x = px;
    *out_y = py;
    return true;
}

/* ---- Householder QR Reduction ---- */

bool linalg_qr_reduce(int m, int n, const double *A, double *R, double *b_inout) {
    if (m < n || n <= 0 || n > LINALG_MAX_COLS || !A || !R) {
        return false;
    }

    double *W = (double *)malloc((size_t)(m * n) * sizeof(double));
    if (!W) {
        return false;
    }
    memcpy(W, A, (size_t)(m * n) * sizeof(double));

    for (int k = 0; k < n; ++k) {
        /* Max-norm scaling prevents overflow/underflow during norm squared */
        double scale = 0.0;
        for (int i = k; i < m; ++i) {
            const double av = fabs(W[i * n + k]);
            if (av > scale) scale = av;
        }
        if (scale > 0.0) {
            double s = 0.0;
            for (int i = k; i < m; ++i) {
                W[i * n + k] /= scale;
                s += W[i * n + k] * W[i * n + k];
            }
            const double norm = sqrt(s);
            const double x0 = W[k * n + k];
            const double alpha = -copysign(norm, x0);
            const double u0 = x0 - alpha;
            W[k * n + k] = u0;

            /* v^T v = (x0 - alpha)^2 + (s - x0^2) = 2 * s - 2 * x0 * alpha = -2 * (x0 * alpha - s) */
            const double h = x0 * alpha - s; /* strictly negative since s > 0 and x0*alpha <= 0 */
            if (fabs(h) > 0.0) {
                for (int j = k + 1; j < n; ++j) {
                    double dot = 0.0;
                    for (int i = k; i < m; ++i) {
                        dot += W[i * n + k] * W[i * n + j];
                    }
                    const double factor = dot / h;
                    for (int i = k; i < m; ++i) {
                        W[i * n + j] += factor * W[i * n + k];
                    }
                }
                if (b_inout) {
                    double dot = 0.0;
                    for (int i = k; i < m; ++i) {
                        dot += W[i * n + k] * b_inout[i];
                    }
                    const double factor = dot / h;
                    for (int i = k; i < m; ++i) {
                        b_inout[i] += factor * W[i * n + k];
                    }
                }
            }
            W[k * n + k] = scale * alpha;
        } else {
            W[k * n + k] = 0.0;
        }
    }

    memset(R, 0, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            R[i * n + j] = W[i * n + j];
        }
    }

    free(W);
    return true;
}

/* ---- Golub-Reinsch Bidiagonal SVD on n x n matrix ---- */

static void apply_col_givens(int n, double *M, int c1, int c2, double c, double s) {
    /* M[:, c1]' =  c * M[:, c1] + s * M[:, c2]
       M[:, c2]' = -s * M[:, c1] + c * M[:, c2] */
    for (int r = 0; r < n; ++r) {
        const double x = M[r * n + c1];
        const double y = M[r * n + c2];
        M[r * n + c1] =  c * x + s * y;
        M[r * n + c2] = -s * x + c * y;
    }
}

bool linalg_svd_square(int n, const double *A, double *U_out, double *S_out, double *V_out) {
    if (n <= 0 || n > LINALG_MAX_COLS || !A || !S_out) {
        return false;
    }

    double B[LINALG_MAX_COLS * LINALG_MAX_COLS];
    double U[LINALG_MAX_COLS * LINALG_MAX_COLS];
    double V[LINALG_MAX_COLS * LINALG_MAX_COLS];
    double d[LINALG_MAX_COLS];
    double e[LINALG_MAX_COLS];
    double h_u[LINALG_MAX_COLS];
    double h_v[LINALG_MAX_COLS];

    memcpy(B, A, (size_t)(n * n) * sizeof(double));
    memset(d, 0, sizeof(d));
    memset(e, 0, sizeof(e));
    memset(h_u, 0, sizeof(h_u));
    memset(h_v, 0, sizeof(h_v));

    /* Phase A: Householder bidiagonalization A = U_b * B * V_b^T */
    double anorm = 0.0;
    for (int i = 0; i < n; ++i) {
        /* Left Householder on column i, rows i .. n-1 */
        double scale = 0.0;
        for (int k = i; k < n; ++k) {
            const double av = fabs(B[k * n + i]);
            if (av > scale) scale = av;
        }
        if (scale > 0.0) {
            double s = 0.0;
            for (int k = i; k < n; ++k) {
                B[k * n + i] /= scale;
                s += B[k * n + i] * B[k * n + i];
            }
            const double f = B[i * n + i];
            const double g = -copysign(sqrt(s), f);
            const double h = f * g - s;
            B[i * n + i] = f - g;
            d[i] = scale * g;
            h_u[i] = h;

            for (int j = i + 1; j < n; ++j) {
                double dot = 0.0;
                for (int k = i; k < n; ++k) {
                    dot += B[k * n + i] * B[k * n + j];
                }
                const double factor = dot / h;
                for (int k = i; k < n; ++k) {
                    B[k * n + j] += factor * B[k * n + i];
                }
            }
        } else {
            d[i] = 0.0;
            h_u[i] = 0.0;
        }

        /* Right Householder on row i, cols i+1 .. n-1 */
        if (i < n - 2) {
            scale = 0.0;
            for (int k = i + 1; k < n; ++k) {
                const double av = fabs(B[i * n + k]);
                if (av > scale) scale = av;
            }
            if (scale > 0.0) {
                double s = 0.0;
                for (int k = i + 1; k < n; ++k) {
                    B[i * n + k] /= scale;
                    s += B[i * n + k] * B[i * n + k];
                }
                const double f = B[i * n + (i + 1)];
                const double g = -copysign(sqrt(s), f);
                const double h = f * g - s;
                B[i * n + (i + 1)] = f - g;
                e[i + 1] = scale * g;
                h_v[i] = h;

                for (int j = i + 1; j < n; ++j) {
                    double dot = 0.0;
                    for (int k = i + 1; k < n; ++k) {
                        dot += B[j * n + k] * B[i * n + k];
                    }
                    const double factor = dot / h;
                    for (int k = i + 1; k < n; ++k) {
                        B[j * n + k] += factor * B[i * n + k];
                    }
                }
            } else {
                e[i + 1] = 0.0;
                h_v[i] = 0.0;
            }
        } else if (i == n - 2) {
            e[n - 1] = B[i * n + (n - 1)];
            h_v[i] = 0.0;
        }

        const double col_norm = fabs(d[i]) + fabs(e[i]);
        if (col_norm > anorm) anorm = col_norm;
    }

    /* Backward accumulation of V = R_0 * ... * R_{n-3} */
    memset(V, 0, sizeof(V));
    if (n >= 1) {
        V[(n - 1) * n + (n - 1)] = 1.0;
    }
    for (int i = n - 2; i >= 0; --i) {
        V[i * n + i] = 1.0;
        if (i < n - 2 && fabs(h_v[i]) > 0.0) {
            for (int j = i + 1; j < n; ++j) {
                double dot = 0.0;
                for (int k = i + 1; k < n; ++k) {
                    dot += B[i * n + k] * V[k * n + j];
                }
                const double factor = dot / h_v[i];
                for (int k = i + 1; k < n; ++k) {
                    V[k * n + j] += factor * B[i * n + k];
                }
            }
        }
    }

    /* Backward accumulation of U = L_0 * ... * L_{n-1} */
    memset(U, 0, sizeof(U));
    for (int i = n - 1; i >= 0; --i) {
        if (fabs(h_u[i]) > 0.0) {
            for (int j = i + 1; j < n; ++j) {
                double dot = 0.0;
                for (int k = i; k < n; ++k) {
                    dot += B[k * n + i] * U[k * n + j];
                }
                const double factor = dot / h_u[i];
                for (int k = i; k < n; ++k) {
                    U[k * n + j] += factor * B[k * n + i];
                }
            }
            const double u_i = B[i * n + i];
            const double col_factor = u_i / h_u[i];
            for (int k = i; k < n; ++k) {
                U[k * n + i] = col_factor * B[k * n + i];
            }
        }
        U[i * n + i] += 1.0;
    }

    /* Phase B: Implicit Golub-Kahan QR iteration on bidiagonal (d, e) */
    const double tol = 16.0 * DBL_EPSILON;
    for (int k = n - 1; k >= 0; --k) {
        int converged = 0;
        for (int iter = 0; iter < 100; ++iter) {
            int l = k;
            int split_found = 0;
            for (; l > 0; --l) {
                const double scale_e = fabs(d[l - 1]) + fabs(d[l]);
                if (fabs(e[l]) <= tol * (scale_e > 0.0 ? scale_e : anorm)) {
                    e[l] = 0.0;
                    split_found = 1;
                    break;
                }
                if (fabs(d[l - 1]) <= tol * anorm) {
                    /* Zero diagonal d[l-1]: chase e[l] out of row l-1 */
                    double f = e[l];
                    e[l] = 0.0;
                    for (int i = l; i <= k; ++i) {
                        const double g = d[i];
                        const double r = hypot(f, g);
                        double c = 1.0, s = 0.0;
                        if (r > 0.0) {
                            c = g / r;
                            s = f / r;
                        }
                        d[i] = r;
                        /* G^T = [c -s; s c] applied to rows l-1 and i => U[:, l-1]' = c*U[:,l-1] - s*U[:,i] */
                        apply_col_givens(n, U, l - 1, i, c, -s);
                        if (i < k) {
                            f = -s * e[i + 1];
                            e[i + 1] = c * e[i + 1];
                        }
                    }
                    break;
                }
            }
            if (l == 0) {
                split_found = 1;
            }
            if (!split_found) {
                continue;
            }

            if (l == k) {
                if (d[k] < 0.0) {
                    d[k] = -d[k];
                    for (int r = 0; r < n; ++r) {
                        V[r * n + k] = -V[r * n + k];
                    }
                }
                converged = 1;
                break;
            }

            /* Wilkinson shift from bottom 2x2 of B_{l:k}^T * B_{l:k} */
            const int m = k - 1;
            const double dm = d[m];
            const double dk = d[k];
            const double ek = e[k];
            const double em = (m > l) ? e[m] : 0.0;

            const double t_mm = dm * dm + em * em;
            const double t_kk = dk * dk + ek * ek;
            const double t_mk = dm * ek;

            double mu = t_kk;
            if (fabs(t_mk) > 0.0) {
                const double delta = 0.5 * (t_mm - t_kk);
                const double denom = delta + copysign(hypot(delta, t_mk), delta);
                mu = t_kk - (t_mk * t_mk) / denom;
            }

            /* Initial bulge vector in T = B^T B */
            double f = d[l] * d[l] - mu;
            double g = d[l] * e[l + 1];

            for (int i = l; i < k; ++i) {
                /* Right Givens rotation on columns i and i+1 */
                double r = hypot(f, g);
                double c = 1.0, s = 0.0;
                if (r > 0.0) {
                    c = f / r;
                    s = g / r;
                }
                if (i > l) {
                    e[i] = r;
                }
                const double d_i = d[i];
                const double e_ip1 = e[i + 1];
                const double d_ip1 = d[i + 1];

                const double b_ii   =  c * d_i + s * e_ip1;
                const double b_iip1 = -s * d_i + c * e_ip1;
                const double bulge  =  s * d_ip1;
                const double d_mid  =  c * d_ip1;

                apply_col_givens(n, V, i, i + 1, c, s);

                /* Left Givens rotation on rows i and i+1 to zero bulge at (i+1, i) */
                r = hypot(b_ii, bulge);
                if (r > 0.0) {
                    c = b_ii / r;
                    s = bulge / r;
                } else {
                    c = 1.0;
                    s = 0.0;
                }
                d[i] = r;
                f =  c * b_iip1 + s * d_mid;
                d[i + 1] = -s * b_iip1 + c * d_mid;

                if (i + 1 < k) {
                    g = s * e[i + 2];
                    e[i + 2] = c * e[i + 2];
                }
                apply_col_givens(n, U, i, i + 1, c, s);
            }
            e[l] = 0.0;
            e[k] = f;
        }
        if (!converged) {
            return false;
        }
    }

    /* Phase C: Sort singular values descending and permute columns of U and V */
    int perm[LINALG_MAX_COLS];
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = 0; i < n - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (d[perm[j]] > d[perm[best]]) {
                best = j;
            }
        }
        if (best != i) {
            const int tmp = perm[i];
            perm[i] = perm[best];
            perm[best] = tmp;
        }
    }

    for (int j = 0; j < n; ++j) {
        const int src_col = perm[j];
        S_out[j] = d[src_col];
        if (U_out) {
            for (int r = 0; r < n; ++r) {
                U_out[r * n + j] = U[r * n + src_col];
            }
        }
        if (V_out) {
            for (int r = 0; r < n; ++r) {
                V_out[r * n + j] = V[r * n + src_col];
            }
        }
    }

    return true;
}

bool linalg_svd_tall_rv(int m, int n, const double *A, double *S, double *V) {
    if (m <= 0 || n <= 0 || n > LINALG_MAX_COLS || !A || !S || !V) {
        return false;
    }
    double R[LINALG_MAX_COLS * LINALG_MAX_COLS];
    if (m >= n) {
        if (!linalg_qr_reduce(m, n, A, R, NULL)) {
            return false;
        }
    } else {
        /* Pad with (n - m) zero rows (e.g. 4-point DLT has m=8, n=9) */
        memset(R, 0, (size_t)(n * n) * sizeof(double));
        memcpy(R, A, (size_t)(m * n) * sizeof(double));
    }
    return linalg_svd_square(n, R, NULL, S, V);
}

bool linalg_pinv_solve(int m, int n, const double *A, const double *b,
                       double *x, double *cond_out) {
    if (m < n || n <= 0 || n > LINALG_MAX_COLS || !A || !b || !x) {
        return false;
    }

    double *qt_b = (double *)malloc((size_t)m * sizeof(double));
    if (!qt_b) {
        return false;
    }
    memcpy(qt_b, b, (size_t)m * sizeof(double));

    double R[LINALG_MAX_COLS * LINALG_MAX_COLS];
    if (!linalg_qr_reduce(m, n, A, R, qt_b)) {
        free(qt_b);
        return false;
    }

    double U[LINALG_MAX_COLS * LINALG_MAX_COLS];
    double V[LINALG_MAX_COLS * LINALG_MAX_COLS];
    double S[LINALG_MAX_COLS];
    if (!linalg_svd_square(n, R, U, S, V)) {
        free(qt_b);
        return false;
    }

    if (cond_out) {
        if (S[n - 1] > 0.0) {
            *cond_out = S[0] / S[n - 1];
        } else {
            *cond_out = INFINITY;
        }
    }

    const double sv_tol = (double)(m > n ? m : n) * DBL_EPSILON * S[0];
    double tmp[LINALG_MAX_COLS];
    for (int i = 0; i < n; ++i) {
        double ut_c = 0.0;
        for (int r = 0; r < n; ++r) {
            ut_c += U[r * n + i] * qt_b[r];
        }
        if (S[i] > sv_tol) {
            tmp[i] = ut_c / S[i];
        } else {
            tmp[i] = 0.0;
        }
    }

    for (int r = 0; r < n; ++r) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += V[r * n + i] * tmp[i];
        }
        x[r] = sum;
    }

    free(qt_b);
    return true;
}

/* ---- Cyclic Jacobi Symmetric Eigensolver ---- */

bool linalg_jacobi_eig(int n, const double *M, double *evals, double *evecs) {
    if (n <= 0 || n > LINALG_MAX_COLS || !M || !evals || !evecs) {
        return false;
    }

    double A[LINALG_MAX_COLS * LINALG_MAX_COLS];
    double V[LINALG_MAX_COLS * LINALG_MAX_COLS];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            /* Symmetrize input defensively */
            A[i * n + j] = 0.5 * (M[i * n + j] + M[j * n + i]);
            V[i * n + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    double frob = mat_frobenius_norm(n, n, A);
    const double sweep_tol = (frob > 0.0) ? (1e-15 * frob) : 0.0;

    int converged = 0;
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off_sum = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                off_sum += fabs(A[p * n + q]);
            }
        }
        if (off_sum <= sweep_tol) {
            converged = 1;
            break;
        }

        const double thresh = (sweep < 4) ? (0.2 * off_sum / (double)(n * n)) : 0.0;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                const double abs_apq = fabs(apq);
                if (abs_apq == 0.0) continue;

                const double app = A[p * n + p];
                const double aqq = A[q * n + q];

                if (sweep >= 4 && abs_apq <= 1e-16 * (fabs(app) + fabs(aqq))) {
                    A[p * n + q] = 0.0;
                    A[q * n + p] = 0.0;
                    continue;
                }
                if (abs_apq <= thresh) {
                    continue;
                }

                const double tau = (aqq - app) / (2.0 * apq);
                const double t = copysign(1.0, tau) / (fabs(tau) + sqrt(1.0 + tau * tau));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                const double rho = s / (1.0 + c);

                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    const double arp = A[r * n + p];
                    const double arq = A[r * n + q];
                    const double nrp = arp - s * (arq + rho * arp);
                    const double nrq = arq + s * (arp - rho * arq);
                    A[r * n + p] = nrp;
                    A[p * n + r] = nrp;
                    A[r * n + q] = nrq;
                    A[q * n + r] = nrq;
                }

                for (int r = 0; r < n; ++r) {
                    const double vrp = V[r * n + p];
                    const double vrq = V[r * n + q];
                    V[r * n + p] = vrp - s * (vrq + rho * vrp);
                    V[r * n + q] = vrq + s * (vrp - rho * vrq);
                }
            }
        }
    }
    if (!converged) {
        /* Still check final off-diagonal residual */
        double off_sum = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                off_sum += fabs(A[p * n + q]);
            }
        }
        if (off_sum > 1e-10 * (frob > 0.0 ? frob : 1.0)) {
            return false;
        }
    }

    int perm[LINALG_MAX_COLS];
    for (int i = 0; i < n; ++i) perm[i] = i;
    for (int i = 0; i < n - 1; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            const int pj = perm[j];
            const int pb = perm[best];
            if (A[pj * n + pj] > A[pb * n + pb]) {
                best = j;
            }
        }
        if (best != i) {
            const int tmp = perm[i];
            perm[i] = perm[best];
            perm[best] = tmp;
        }
    }

    for (int j = 0; j < n; ++j) {
        const int src_col = perm[j];
        evals[j] = A[src_col * n + src_col];
        for (int r = 0; r < n; ++r) {
            evecs[r * n + j] = V[r * n + src_col];
        }
    }

    return true;
}

#ifndef PANO_LINALG_H
#define PANO_LINALG_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Maximum column count supported without heap allocation inside small-matrix
 * decompositions (DLT uses n = 9 or n = 8; 16 gives generous headroom).
 */
#define LINALG_MAX_COLS 16

/* ---- General row-major dense matrix helpers ---- */

/** C (m x p) = A (m x k) * B (k x p). C must not alias A or B. */
void mat_mul(int m, int k, int p, const double *A, const double *B, double *C);

/** AT (n x m) = A^T where A is m x n. AT must not alias A. */
void mat_transpose(int m, int n, const double *A, double *AT);

/** M (n x n) = A^T * A where A is m x n. Explicitly forms the normal matrix. */
void mat_ata(int m, int n, const double *A, double *M);

/** y (m) = A (m x n) * x (n). y must not alias x. */
void mat_vec_mul(int m, int n, const double *A, const double *x, double *y);

/** Frobenius norm sqrt(sum(A_ij^2)) of an m x n matrix. */
double mat_frobenius_norm(int m, int n, const double *A);

/* ---- Exact 3x3 projective geometry helpers ---- */

/** C = A * B for 3x3 row-major matrices. Safe if C aliases A or B. */
void mat3_mul(const double A[9], const double B[9], double C[9]);

/** Determinant of a 3x3 row-major matrix. */
double mat3_det(const double A[9]);

/**
 * Inverse of a 3x3 matrix via exact adjugate / determinant.
 * Returns false if |det(A)| <= 1e-15. Safe if A_inv aliases A.
 */
bool mat3_inv(const double A[9], double A_inv[9]);

/**
 * Project 2D point (x, y) through 3x3 homography H:
 *   [w*x', w*y', w]^T = H * [x, y, 1]^T
 * Returns false if |w| <= 1e-12.
 */
bool mat3_apply_point(const double H[9], double x, double y, double *out_x, double *out_y);

/* ---- Decompositions & Solvers (pure C11, zero external BLAS/LAPACK) ---- */

/**
 * Householder QR reduction of tall matrix A (m x n, m >= n, n <= LINALG_MAX_COLS)
 * without forming A^T A.
 *
 * Outputs the upper-triangular factor R (n x n, row-major, zero below diagonal).
 * If b_inout (length m) is non-NULL, applies Q^T in-place so its first n entries
 * equal (Q^T b)[0..n-1].
 *
 * Returns true on success.
 */
bool linalg_qr_reduce(int m, int n, const double *A, double *R, double *b_inout);

/**
 * Golub-Reinsch SVD of an n x n square matrix A (n <= LINALG_MAX_COLS):
 *   A = U * diag(S) * V^T
 *
 * - U (n x n): left singular vectors (columns), may be NULL if not needed.
 * - S (n):     singular values sorted descending S[0] >= S[1] >= ... >= S[n-1] >= 0.
 * - V (n x n): right singular vectors (columns), may be NULL if not needed.
 *
 * Uses Householder bidiagonalization + implicit Golub-Kahan QR iteration with
 * Wilkinson shifts. Returns true on convergence.
 */
bool linalg_svd_square(int n, const double *A, double *U, double *S, double *V);

/**
 * Thin SVD for tall or minimally underdetermined matrices A (m x n, n <= LINALG_MAX_COLS)
 * via Householder QR (when m >= n) or zero-row padding (when m < n, e.g. 4-point DLT
 * where m=8, n=9) followed by square SVD of R:
 *   A = Q * R,  R = U_R * diag(S) * V^T  =>  S and V match A directly
 * without squaring the condition number kappa(A).
 *
 * - S (n):     singular values sorted descending.
 * - V (n x n): right singular vectors (columns). Last column V[:, n-1] is the
 *              unit right singular vector for S[n-1] (least-squares nullvector).
 */
bool linalg_svd_tall_rv(int m, int n, const double *A, double *S, double *V);

/**
 * Moore-Penrose pseudo-inverse least-squares solver for min ||A x - b||_2
 * (m >= n, n <= LINALG_MAX_COLS), implemented via Householder QR + SVD of R.
 *
 * Truncates singular values <= max(m, n) * DBL_EPSILON * S[0].
 * If cond_out != NULL, writes kappa(A) = S[0] / S[n-1] (or INFINITY if S[n-1]==0).
 */
bool linalg_pinv_solve(int m, int n, const double *A, const double *b,
                       double *x, double *cond_out);

/**
 * Cyclic Jacobi eigensolver for a real symmetric n x n matrix M (n <= LINALG_MAX_COLS):
 *   M * evecs[:, k] = evals[k] * evecs[:, k]
 *
 * - evals (n):     eigenvalues sorted descending evals[0] >= ... >= evals[n-1].
 * - evecs (n x n): orthonormal eigenvectors stored as columns matching evals.
 *                  Last column evecs[:, n-1] corresponds to the smallest eigenvalue.
 */
bool linalg_jacobi_eig(int n, const double *M, double *evals, double *evecs);

#ifdef __cplusplus
}
#endif

#endif /* PANO_LINALG_H */

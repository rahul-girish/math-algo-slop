#ifndef PANO_DLT_H
#define PANO_DLT_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DLT_SOLVER_SVD  = 0, /* Homogeneous DLT: nullvector via QR + Golub-Reinsch SVD */
    DLT_SOLVER_ATA  = 1, /* Homogeneous DLT: smallest eigenvector of A^T A via Cyclic Jacobi */
    DLT_SOLVER_PINV = 2  /* Inhomogeneous DLT (h33 = 1): Moore-Penrose pseudo-inverse */
} DltSolverType;

typedef struct {
    double x;
    double y;
} Point2D;

typedef struct {
    Point2D src;
    Point2D dst;
} MatchPair;

typedef struct {
    double H[9];     /* Estimated 3x3 homography (row-major), src -> dst */
    double cond_A;   /* Effective condition number sigma_1 / sigma_8 of design matrix */
    double cond_ATA; /* cond_A^2, representing normal-equation conditioning */
    int success;     /* 1 on valid non-degenerate estimate, 0 on failure */
} DltResult;

typedef struct {
    double fwd_rmse;   /* sqrt(mean(||dst - pi(H*src)||^2)) in pixels */
    double sym_rmse;   /* sqrt(mean(0.5*(||dst - pi(H*src)||^2 + ||src - pi(H^-1*dst)||^2))) */
    double median_err; /* Median per-point error (symmetric if H invertible, else forward) */
    double p95_err;    /* 95th percentile per-point error */
    double max_err;    /* Maximum per-point error */
} ErrorStats;

/** Human-readable solver tag ("svd", "ata", "pinv"). */
const char *dlt_solver_name(DltSolverType solver);

/**
 * Isotropic Hartley coordinate normalization:
 * Translates centroid to (0, 0) and scales so mean distance from origin is sqrt(2).
 *
 *   T = [ s, 0, -s * mx ]      T_inv = [ 1/s,   0, mx ]
 *       [ 0, s, -s * my ]              [   0, 1/s, my ]
 *       [ 0, 0,       1 ]              [   0,   0,  1 ]
 */
bool dlt_hartley_normalize(const Point2D *pts, int n, Point2D *norm_pts,
                           double T[9], double T_inv[9]);

/**
 * Populate the 2n x 9 DLT design matrix A (row-major) from n point correspondences:
 *   row 2i  : [ -x, -y, -1,  0,  0,  0, x'*x, x'*y, x' ]
 *   row 2i+1: [  0,  0,  0, -x, -y, -1, y'*x, y'*y, y' ]
 */
void dlt_build_matrix(const MatchPair *pairs, int n, double *A);

/**
 * Estimate homography H (src -> dst) from n >= 4 correspondences using the
 * selected solver and optional Hartley coordinate normalization (normalize != 0).
 * Computes cond_A and cond_ATA diagnostics.
 */
bool dlt_estimate(const MatchPair *pairs, int n, DltSolverType solver,
                  int normalize, DltResult *out);

/**
 * Extended variant with control over diagnostic condition-number computation
 * (set compute_cond = 0 inside tight RANSAC inner loops).
 */
bool dlt_estimate_ex(const MatchPair *pairs, int n, DltSolverType solver,
                     int normalize, int compute_cond, DltResult *out);

/**
 * Evaluate forward and symmetric reprojection error statistics of H on pairs[0..n-1].
 */
bool dlt_eval_errors(const double H[9], const MatchPair *pairs, int n, ErrorStats *stats);

/**
 * Scale- and sign-invariant matrix discrepancy between estimated H_est and H_gt:
 *   min_{s in {+1, -1}} || H_est / ||H_est||_F - s * H_gt / ||H_gt||_F ||_F
 */
double dlt_homography_matrix_err(const double H_est[9], const double H_gt[9]);

#ifdef __cplusplus
}
#endif

#endif /* PANO_DLT_H */

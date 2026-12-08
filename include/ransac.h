#ifndef PANO_RANSAC_H
#define PANO_RANSAC_H

#include "dlt.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    DltSolverType solver;
    int normalize;           /* 1 = Hartley coordinate normalization, 0 = raw coords */
    double inlier_thresh_px; /* Consensus error threshold in pixels (default 3.0) */
    double confidence;       /* Adaptive stopping confidence (default 0.995) */
    int max_iters;           /* Hard cap on RANSAC iterations (default 2000) */
    uint64_t seed;           /* Deterministic PRNG seed (default 42) */
    int use_symmetric_error; /* 1 = symmetric transfer error, 0 = forward transfer error */
} RansacConfig;

typedef struct {
    double H[9];             /* Final refitted 3x3 homography */
    uint8_t *inlier_mask;    /* Allocated array of length n (1 = inlier, 0 = outlier) */
    int num_points;          /* Total number of input correspondences */
    int num_inliers;         /* Number of inliers in best consensus set */
    int iterations_run;      /* Actual RANSAC iterations executed */
    double cond_A;           /* Effective cond(A) on final inlier refit */
    ErrorStats inlier_stats; /* Error metrics evaluated over inliers only */
    ErrorStats all_stats;    /* Error metrics evaluated over all correspondences */
    double elapsed_ms;       /* Total runtime in milliseconds */
    int success;             /* 1 on success, 0 on failure */
} RansacResult;

/** Construct default RANSAC configuration for the given solver & norm flag. */
RansacConfig ransac_default_config(DltSolverType solver, int normalize);

/**
 * Returns true if any 3 of the 4 points in quad are nearly collinear in either
 * src or dst (2 * triangle area <= 1e-4).
 */
bool ransac_is_degenerate_quad(const MatchPair quad[4]);

/**
 * Estimate a robust homography inside an adaptive RANSAC loop, followed by a
 * least-squares refit on all consensus inliers using the same solver & norm.
 * Caller must free res->inlier_mask via ransac_free_result(res).
 */
bool ransac_estimate_homography(const MatchPair *pairs, int n,
                                const RansacConfig *cfg, RansacResult *res);

/** Release resources owned by RansacResult. */
void ransac_free_result(RansacResult *res);

#ifdef __cplusplus
}
#endif

#endif /* PANO_RANSAC_H */

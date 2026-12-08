#include "ransac.h"
#include "linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Deterministic xoshiro256** PRNG seeded via splitmix64 ---- */

typedef struct {
    uint64_t s[4];
} Xoshiro256;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Xoshiro256 *rng, uint64_t seed) {
    uint64_t sm = seed ? seed : 0x123456789abcdef0ULL;
    for (int i = 0; i < 4; ++i) {
        rng->s[i] = splitmix64(&sm);
    }
}

static uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t rng_next(Xoshiro256 *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;

    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];

    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

static int rng_bound(Xoshiro256 *rng, int upper) {
    return (int)(rng_next(rng) % (uint64_t)upper);
}

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

RansacConfig ransac_default_config(DltSolverType solver, int normalize) {
    RansacConfig cfg;
    cfg.solver = solver;
    cfg.normalize = normalize;
    cfg.inlier_thresh_px = 3.0;
    cfg.confidence = 0.995;
    cfg.max_iters = 2000;
    cfg.seed = 42;
    cfg.use_symmetric_error = 1;
    return cfg;
}

static double tri_double_area(Point2D a, Point2D b, Point2D c) {
    return fabs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
}

bool ransac_is_degenerate_quad(const MatchPair quad[4]) {
    static const int triples[4][3] = {
        {0, 1, 2}, {0, 1, 3}, {0, 2, 3}, {1, 2, 3}
    };
    for (int t = 0; t < 4; ++t) {
        const int i0 = triples[t][0];
        const int i1 = triples[t][1];
        const int i2 = triples[t][2];
        if (tri_double_area(quad[i0].src, quad[i1].src, quad[i2].src) <= 1e-4) {
            return true;
        }
        if (tri_double_area(quad[i0].dst, quad[i1].dst, quad[i2].dst) <= 1e-4) {
            return true;
        }
    }
    return false;
}

static double point_transfer_error(const double H[9], const double H_inv[9],
                                   bool has_inv, int use_sym,
                                   const MatchPair *p) {
    double px = 0.0, py = 0.0;
    if (!mat3_apply_point(H, p->src.x, p->src.y, &px, &py)) {
        return 1e12;
    }
    const double fdx = px - p->dst.x;
    const double fdy = py - p->dst.y;
    const double fwd_sq = fdx * fdx + fdy * fdy;

    if (!use_sym || !has_inv) {
        return sqrt(fwd_sq);
    }

    double bx = 0.0, by = 0.0;
    if (!mat3_apply_point(H_inv, p->dst.x, p->dst.y, &bx, &by)) {
        return 1e12;
    }
    const double bdx = bx - p->src.x;
    const double bdy = by - p->src.y;
    const double bwd_sq = bdx * bdx + bdy * bdy;
    return sqrt(0.5 * (fwd_sq + bwd_sq));
}

bool ransac_estimate_homography(const MatchPair *pairs, int n,
                                const RansacConfig *cfg_in, RansacResult *res) {
    if (!res) {
        return false;
    }
    memset(res, 0, sizeof(*res));
    res->cond_A = INFINITY;

    const double t0 = now_ms();

    if (!pairs || n < 4) {
        res->elapsed_ms = now_ms() - t0;
        return false;
    }

    const RansacConfig cfg = cfg_in ? *cfg_in : ransac_default_config(DLT_SOLVER_SVD, 1);

    res->inlier_mask = (uint8_t *)calloc((size_t)n, sizeof(uint8_t));
    if (!res->inlier_mask) {
        res->elapsed_ms = now_ms() - t0;
        return false;
    }
    res->num_points = n;

    Xoshiro256 rng;
    rng_seed(&rng, cfg.seed);

    const double thresh = (cfg.inlier_thresh_px > 0.0) ? cfg.inlier_thresh_px : 3.0;
    const int hard_cap = (cfg.max_iters > 0) ? cfg.max_iters : 2000;
    const int min_iters = (hard_cap < 50) ? hard_cap : 50;
    int adaptive_cap = hard_cap;

    double best_H[9] = {0};
    int best_inliers = -1;
    double best_score = INFINITY; /* Lower truncated error sum breaks ties */

    int iter = 0;
    for (; iter < adaptive_cap; ++iter) {
        /* Sample 4 distinct indices */
        int idx[4];
        for (int k = 0; k < 4; ++k) {
            int candidate = 0;
            int unique = 0;
            while (!unique) {
                candidate = rng_bound(&rng, n);
                unique = 1;
                for (int prev = 0; prev < k; ++prev) {
                    if (idx[prev] == candidate) {
                        unique = 0;
                        break;
                    }
                }
            }
            idx[k] = candidate;
        }

        MatchPair quad[4];
        for (int k = 0; k < 4; ++k) {
            quad[k] = pairs[idx[k]];
        }
        if (ransac_is_degenerate_quad(quad)) {
            continue;
        }

        DltResult cand;
        if (!dlt_estimate_ex(quad, 4, cfg.solver, cfg.normalize, 0, &cand)) {
            continue;
        }
        if (fabs(mat3_det(cand.H)) <= 1e-12) {
            continue;
        }

        double H_inv[9];
        const bool has_inv = mat3_inv(cand.H, H_inv);

        int count = 0;
        double score = 0.0;
        for (int i = 0; i < n; ++i) {
            const double err = point_transfer_error(
                cand.H, H_inv, has_inv, cfg.use_symmetric_error, &pairs[i]);
            if (err < thresh) {
                ++count;
                score += err;
            } else {
                score += thresh;
            }
        }

        if (count > best_inliers || (count == best_inliers && score < best_score)) {
            best_inliers = count;
            best_score = score;
            memcpy(best_H, cand.H, 9 * sizeof(double));

            const double w = (double)best_inliers / (double)n;
            const double w4 = w * w * w * w;
            if (w4 >= 1.0 - 1e-12) {
                adaptive_cap = min_iters;
            } else if (w4 > 1e-12) {
                const double log_num = log(1.0 - cfg.confidence);
                const double log_den = log(1.0 - w4);
                if (log_den < 0.0) {
                    int est = (int)ceil(log_num / log_den);
                    if (est < min_iters) est = min_iters;
                    if (est < adaptive_cap) adaptive_cap = est;
                }
            }
        }
    }

    res->iterations_run = iter;

    if (best_inliers < 4) {
        res->elapsed_ms = now_ms() - t0;
        return false;
    }

    /* Gather consensus inliers and refit using the same solver & norm */
    MatchPair *inlier_pairs = (MatchPair *)malloc((size_t)best_inliers * sizeof(MatchPair));
    if (!inlier_pairs) {
        res->elapsed_ms = now_ms() - t0;
        return false;
    }

    double best_H_inv[9];
    const bool has_best_inv = mat3_inv(best_H, best_H_inv);
    int k_in = 0;
    for (int i = 0; i < n; ++i) {
        const double err = point_transfer_error(
            best_H, best_H_inv, has_best_inv, cfg.use_symmetric_error, &pairs[i]);
        if (err < thresh && k_in < best_inliers) {
            inlier_pairs[k_in++] = pairs[i];
            res->inlier_mask[i] = 1;
        }
    }

    DltResult refit;
    if (k_in >= 4 && dlt_estimate_ex(inlier_pairs, k_in, cfg.solver, cfg.normalize, 1, &refit)) {
        memcpy(res->H, refit.H, 9 * sizeof(double));
        res->cond_A = refit.cond_A;
    } else {
        /* Fallback to minimal 4-pt model if refit fails */
        memcpy(res->H, best_H, 9 * sizeof(double));
        res->cond_A = INFINITY;
    }

    /* Recompute final inlier mask and error statistics against refitted H */
    double final_H_inv[9];
    const bool has_final_inv = mat3_inv(res->H, final_H_inv);
    int final_inliers = 0;
    for (int i = 0; i < n; ++i) {
        const double err = point_transfer_error(
            res->H, final_H_inv, has_final_inv, cfg.use_symmetric_error, &pairs[i]);
        if (err < thresh) {
            res->inlier_mask[i] = 1;
            inlier_pairs[final_inliers < best_inliers ? final_inliers : (best_inliers - 1)] = pairs[i];
            ++final_inliers;
        } else {
            res->inlier_mask[i] = 0;
        }
    }
    res->num_inliers = final_inliers;

    /* Evaluate error stats on final inliers */
    if (final_inliers > 0) {
        MatchPair *final_set = (MatchPair *)malloc((size_t)final_inliers * sizeof(MatchPair));
        if (final_set) {
            int p = 0;
            for (int i = 0; i < n; ++i) {
                if (res->inlier_mask[i]) {
                    final_set[p++] = pairs[i];
                }
            }
            dlt_eval_errors(res->H, final_set, final_inliers, &res->inlier_stats);
            free(final_set);
        }
    }
    dlt_eval_errors(res->H, pairs, n, &res->all_stats);

    free(inlier_pairs);
    res->elapsed_ms = now_ms() - t0;
    res->success = 1;
    return true;
}

void ransac_free_result(RansacResult *res) {
    if (res) {
        free(res->inlier_mask);
        res->inlier_mask = NULL;
    }
}

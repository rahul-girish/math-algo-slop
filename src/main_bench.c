#include "cv_bridge.h"
#include "dlt.h"
#include "linalg.h"
#include "ransac.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- Deterministic PRNG + Box-Muller Gaussian noise for benchmarks ---- */

typedef struct {
    uint64_t s[4];
} BenchRng;

static uint64_t splitmix64_b(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void brng_seed(BenchRng *rng, uint64_t seed) {
    uint64_t sm = seed ? seed : 0xdeadbeefcafebabeULL;
    for (int i = 0; i < 4; ++i) rng->s[i] = splitmix64_b(&sm);
}

static uint64_t rotl64_b(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t brng_u64(BenchRng *rng) {
    const uint64_t res = rotl64_b(rng->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = rotl64_b(rng->s[3], 45);
    return res;
}

static double brng_uniform(BenchRng *rng) {
    return (double)(brng_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

static double brng_gauss(BenchRng *rng, double sigma) {
    if (sigma <= 0.0) return 0.0;
    double u1 = brng_uniform(rng);
    double u2 = brng_uniform(rng);
    if (u1 < 1e-15) u1 = 1e-15;
    return sigma * sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static double get_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    DltSolverType solver;
    int norm;
} Variant;

static const Variant VARIANTS[6] = {
    {DLT_SOLVER_SVD,  0},
    {DLT_SOLVER_SVD,  1},
    {DLT_SOLVER_ATA,  0},
    {DLT_SOLVER_ATA,  1},
    {DLT_SOLVER_PINV, 0},
    {DLT_SOLVER_PINV, 1}
};

static int cmp_dbl(const void *a, const void *b) {
    const double da = *(const double *)a;
    const double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    if (n <= 0) return NAN;
    qsort(arr, (size_t)n, sizeof(double), cmp_dbl);
    return (n % 2 == 1) ? arr[n / 2] : 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

static double p95_of(double *arr, int n) {
    if (n <= 0) return NAN;
    qsort(arr, (size_t)n, sizeof(double), cmp_dbl);
    int idx = (int)((double)(n - 1) * 0.95);
    return arr[idx];
}

static double eval_clean_grid_rmse(const double H_est[9], const double H_gt[9],
                                   double x_min, double x_max,
                                   double y_min, double y_max) {
    const int G = 10;
    double sum_sq = 0.0;
    int count = 0;
    for (int iy = 0; iy < G; ++iy) {
        const double y = y_min + (y_max - y_min) * ((double)iy / (double)(G - 1));
        for (int ix = 0; ix < G; ++ix) {
            const double x = x_min + (x_max - x_min) * ((double)ix / (double)(G - 1));
            double gx = 0.0, gy = 0.0;
            double ex = 0.0, ey = 0.0;
            if (!mat3_apply_point(H_gt, x, y, &gx, &gy)) return INFINITY;
            if (!mat3_apply_point(H_est, x, y, &ex, &ey)) return INFINITY;
            const double dx = ex - gx;
            const double dy = ey - gy;
            const double sq = dx * dx + dy * dy;
            if (!isfinite(sq)) return INFINITY;
            sum_sq += sq;
            ++count;
        }
    }
    return sqrt(sum_sq / (double)count);
}

static void generate_synthetic_pairs(BenchRng *rng, const double H_gt[9],
                                     int n_total, double outlier_ratio, double sigma,
                                     double x_min, double x_max,
                                     double y_min, double y_max,
                                     MatchPair *pairs, uint8_t *gt_inliers) {
    const int n_outliers = (int)llround((double)n_total * outlier_ratio);
    const int n_inliers = n_total - n_outliers;
    const double span_x = x_max - x_min;
    const double span_y = y_max - y_min;

    for (int i = 0; i < n_total; ++i) {
        const double sx = x_min + span_x * brng_uniform(rng);
        const double sy = y_min + span_y * brng_uniform(rng);
        pairs[i].src.x = sx + brng_gauss(rng, sigma);
        pairs[i].src.y = sy + brng_gauss(rng, sigma);

        if (i < n_inliers) {
            double dx = 0.0, dy = 0.0;
            mat3_apply_point(H_gt, sx, sy, &dx, &dy);
            pairs[i].dst.x = dx + brng_gauss(rng, sigma);
            pairs[i].dst.y = dy + brng_gauss(rng, sigma);
            gt_inliers[i] = 1;
        } else {
            pairs[i].dst.x = x_min + span_x * brng_uniform(rng);
            pairs[i].dst.y = y_min + span_y * brng_uniform(rng);
            gt_inliers[i] = 0;
        }
    }
}

/* Realistic camera homography on 1000x800 image plane */
static const double DEFAULT_H_GT[9] = {
    0.92, -0.08, 185.0,
    0.07,  0.95,  45.0,
    1.8e-4, -1.1e-4, 1.0
};

static int run_noise_sweep(const char *csv_path) {
    FILE *fp = fopen(csv_path, "w");
    if (!fp) return 0;
    fprintf(fp, "mode,solver,norm,sigma_px,trials,mean_clean_rmse,median_clean_rmse,"
                "p95_clean_rmse,mean_mat_err,mean_cond_A,fail_rate,mean_time_ms\n");

    const double sigmas[] = {0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0};
    const int num_sigmas = (int)(sizeof(sigmas) / sizeof(sigmas[0]));
    const int trials = 40;

    for (int mode = 0; mode < 2; ++mode) {
        const char *mode_name = (mode == 0) ? "direct_dlt" : "ransac_30pct";
        const int n_pts = (mode == 0) ? 80 : 150;
        const double out_ratio = (mode == 0) ? 0.0 : 0.30;

        for (int is = 0; is < num_sigmas; ++is) {
            const double sigma = sigmas[is];

            for (int iv = 0; iv < 6; ++iv) {
                const Variant v = VARIANTS[iv];
                double rmse_vals[64];
                double mat_vals[64];
                double cond_vals[64];
                double time_vals[64];
                int ok_count = 0;
                int fail_count = 0;

                for (int t = 0; t < trials; ++t) {
                    BenchRng rng;
                    brng_seed(&rng, 100000ULL + (uint64_t)mode * 10000ULL +
                                    (uint64_t)is * 500ULL + (uint64_t)t);
                    MatchPair pairs[150];
                    uint8_t gt_in[150];
                    generate_synthetic_pairs(&rng, DEFAULT_H_GT, n_pts, out_ratio, sigma,
                                             150.0, 850.0, 80.0, 720.0, pairs, gt_in);

                    double H_est[9] = {0};
                    double cond_A = INFINITY;
                    int success = 0;
                    const double t0 = get_ms();

                    if (mode == 0) {
                        DltResult dres;
                        if (dlt_estimate(pairs, n_pts, v.solver, v.norm, &dres) && dres.success) {
                            memcpy(H_est, dres.H, 9 * sizeof(double));
                            cond_A = dres.cond_A;
                            success = 1;
                        }
                    } else {
                        RansacConfig cfg = ransac_default_config(v.solver, v.norm);
                        cfg.inlier_thresh_px = fmax(3.0, 3.5 * sigma);
                        cfg.max_iters = 1500;
                        cfg.seed = 42ULL + (uint64_t)t;
                        RansacResult rres;
                        if (ransac_estimate_homography(pairs, n_pts, &cfg, &rres) && rres.success) {
                            memcpy(H_est, rres.H, 9 * sizeof(double));
                            cond_A = rres.cond_A;
                            success = 1;
                        }
                        ransac_free_result(&rres);
                    }
                    const double elapsed = get_ms() - t0;

                    double clean_rmse = INFINITY;
                    double merr = INFINITY;
                    if (success) {
                        clean_rmse = eval_clean_grid_rmse(H_est, DEFAULT_H_GT,
                                                          150.0, 850.0, 80.0, 720.0);
                        merr = dlt_homography_matrix_err(H_est, DEFAULT_H_GT);
                    }

                    if (!success || !isfinite(clean_rmse) || clean_rmse > 500.0) {
                        ++fail_count;
                    } else {
                        rmse_vals[ok_count] = clean_rmse;
                        mat_vals[ok_count] = merr;
                        cond_vals[ok_count] = isfinite(cond_A) ? cond_A : 1e16;
                        time_vals[ok_count] = elapsed;
                        ++ok_count;
                    }
                }

                double mean_rmse = NAN, med_rmse = NAN, p95_rmse = NAN;
                double mean_mat = NAN, mean_cond = NAN, mean_time = NAN;
                if (ok_count > 0) {
                    double sr = 0, sm = 0, sc = 0, st = 0;
                    for (int i = 0; i < ok_count; ++i) {
                        sr += rmse_vals[i];
                        sm += mat_vals[i];
                        sc += cond_vals[i];
                        st += time_vals[i];
                    }
                    mean_rmse = sr / ok_count;
                    mean_mat  = sm / ok_count;
                    mean_cond = sc / ok_count;
                    mean_time = st / ok_count;
                    med_rmse  = median_of(rmse_vals, ok_count);
                    p95_rmse  = p95_of(rmse_vals, ok_count);
                }
                fprintf(fp, "%s,%s,%d,%.2f,%d,%.6f,%.6f,%.6f,%.6e,%.4e,%.4f,%.4f\n",
                        mode_name, dlt_solver_name(v.solver), v.norm, sigma, trials,
                        mean_rmse, med_rmse, p95_rmse, mean_mat, mean_cond,
                        (double)fail_count / (double)trials, mean_time);
            }
        }
    }
    fclose(fp);
    return 1;
}

static int run_outlier_sweep(const char *csv_path) {
    FILE *fp = fopen(csv_path, "w");
    if (!fp) return 0;
    fprintf(fp, "solver,norm,outlier_ratio,trials,mean_clean_rmse,median_clean_rmse,"
                "mean_inlier_recall,mean_iters,fail_rate,mean_time_ms\n");

    const double ratios[] = {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    const int num_ratios = (int)(sizeof(ratios) / sizeof(ratios[0]));
    const int trials = 30;
    const int n_pts = 150;

    for (int ir = 0; ir < num_ratios; ++ir) {
        const double ratio = ratios[ir];
        for (int iv = 0; iv < 6; ++iv) {
            const Variant v = VARIANTS[iv];
            double rmse_vals[32];
            double recall_sum = 0.0;
            double iters_sum = 0.0;
            double time_sum = 0.0;
            int ok_count = 0;
            int fail_count = 0;

            for (int t = 0; t < trials; ++t) {
                BenchRng rng;
                brng_seed(&rng, 200000ULL + (uint64_t)ir * 500ULL + (uint64_t)t);
                MatchPair pairs[150];
                uint8_t gt_in[150];
                generate_synthetic_pairs(&rng, DEFAULT_H_GT, n_pts, ratio, 1.0,
                                         150.0, 850.0, 80.0, 720.0, pairs, gt_in);

                RansacConfig cfg = ransac_default_config(v.solver, v.norm);
                cfg.inlier_thresh_px = 3.5;
                cfg.max_iters = 2000;
                cfg.seed = 100ULL + (uint64_t)t;

                RansacResult res;
                int ok = ransac_estimate_homography(pairs, n_pts, &cfg, &res) && res.success;
                double clean_rmse = ok
                    ? eval_clean_grid_rmse(res.H, DEFAULT_H_GT, 150.0, 850.0, 80.0, 720.0)
                    : INFINITY;

                if (!ok || !isfinite(clean_rmse) || clean_rmse > 500.0) {
                    ++fail_count;
                } else {
                    int tp = 0, gt_cnt = 0;
                    for (int i = 0; i < n_pts; ++i) {
                        if (gt_in[i]) {
                            ++gt_cnt;
                            if (res.inlier_mask[i]) ++tp;
                        }
                    }
                    rmse_vals[ok_count++] = clean_rmse;
                    recall_sum += (gt_cnt > 0) ? ((double)tp / (double)gt_cnt) : 0.0;
                    iters_sum += (double)res.iterations_run;
                    time_sum += res.elapsed_ms;
                }
                ransac_free_result(&res);
            }

            double mean_rmse = NAN, med_rmse = NAN;
            double mean_rec = NAN, mean_it = NAN, mean_t = NAN;
            if (ok_count > 0) {
                double s = 0.0;
                for (int i = 0; i < ok_count; ++i) s += rmse_vals[i];
                mean_rmse = s / ok_count;
                med_rmse  = median_of(rmse_vals, ok_count);
                mean_rec  = recall_sum / ok_count;
                mean_it   = iters_sum / ok_count;
                mean_t    = time_sum / ok_count;
            }
            fprintf(fp, "%s,%d,%.2f,%d,%.6f,%.6f,%.4f,%.1f,%.4f,%.4f\n",
                    dlt_solver_name(v.solver), v.norm, ratio, trials,
                    mean_rmse, med_rmse, mean_rec, mean_it,
                    (double)fail_count / (double)trials, mean_t);
        }
    }
    fclose(fp);
    return 1;
}

static int run_scale_sweep(const char *csv_path) {
    FILE *fp = fopen(csv_path, "w");
    if (!fp) return 0;
    fprintf(fp, "solver,norm,scale,trials,mean_rel_rmse,median_rel_rmse,"
                "mean_mat_err,mean_cond_A,mean_cond_ATA,fail_rate\n");

    /* Unit-square homography conjugated by S = diag(scale, scale, 1) */
    const double H_unit[9] = {
        0.92, -0.08, 0.185,
        0.07,  0.95, 0.045,
        0.18, -0.11, 1.000
    };
    const double scales[] = {1.0, 10.0, 100.0, 1000.0, 5000.0, 10000.0, 50000.0};
    const int num_scales = (int)(sizeof(scales) / sizeof(scales[0]));
    const int trials = 30;
    const int n_pts = 80;

    for (int is = 0; is < num_scales; ++is) {
        const double S = scales[is];
        double H_scaled[9] = {
            H_unit[0],     H_unit[1],     H_unit[2] * S,
            H_unit[3],     H_unit[4],     H_unit[5] * S,
            H_unit[6] / S, H_unit[7] / S, H_unit[8]
        };

        for (int iv = 0; iv < 6; ++iv) {
            const Variant v = VARIANTS[iv];
            double rel_vals[32];
            double mat_sum = 0.0, ca_sum = 0.0, cata_sum = 0.0;
            int ok_count = 0, fail_count = 0;

            for (int t = 0; t < trials; ++t) {
                BenchRng rng;
                brng_seed(&rng, 300000ULL + (uint64_t)is * 500ULL + (uint64_t)t);
                MatchPair pairs[80];
                uint8_t gt_in[80];
                /* Relative noise 1e-3 * S so problem is geometrically identical across scales */
                generate_synthetic_pairs(&rng, H_scaled, n_pts, 0.0, 1e-3 * S,
                                         0.15 * S, 0.85 * S, 0.10 * S, 0.90 * S,
                                         pairs, gt_in);

                DltResult res;
                int ok = dlt_estimate(pairs, n_pts, v.solver, v.norm, &res) && res.success;
                double rel_rmse = ok
                    ? eval_clean_grid_rmse(res.H, H_scaled, 0.15 * S, 0.85 * S, 0.10 * S, 0.90 * S) / S
                    : INFINITY;
                double merr = ok ? dlt_homography_matrix_err(res.H, H_scaled) : INFINITY;

                if (!ok || !isfinite(rel_rmse) || rel_rmse > 1.0) {
                    ++fail_count;
                } else {
                    rel_vals[ok_count++] = rel_rmse;
                    mat_sum  += merr;
                    ca_sum   += isfinite(res.cond_A) ? res.cond_A : 1e16;
                    cata_sum += isfinite(res.cond_ATA) ? res.cond_ATA : 1e32;
                }
            }

            double mean_rel = NAN, med_rel = NAN, mean_mat = NAN, mean_ca = NAN, mean_cata = NAN;
            if (ok_count > 0) {
                double s = 0.0;
                for (int i = 0; i < ok_count; ++i) s += rel_vals[i];
                mean_rel  = s / ok_count;
                med_rel   = median_of(rel_vals, ok_count);
                mean_mat  = mat_sum / ok_count;
                mean_ca   = ca_sum / ok_count;
                mean_cata = cata_sum / ok_count;
            }
            fprintf(fp, "%s,%d,%.1f,%d,%.6e,%.6e,%.6e,%.4e,%.4e,%.4f\n",
                    dlt_solver_name(v.solver), v.norm, S, trials,
                    mean_rel, med_rel, mean_mat, mean_ca, mean_cata,
                    (double)fail_count / (double)trials);
        }
    }
    fclose(fp);
    return 1;
}

static int run_h33_stress(const char *csv_path) {
    FILE *fp = fopen(csv_path, "w");
    if (!fp) return 0;
    fprintf(fp, "solver,norm,h33_true,trials,mean_clean_rmse,median_clean_rmse,"
                "mean_mat_err,fail_rate\n");

    const double h33_vals[] = {1.0, 0.1, 0.01, 0.001, 0.0001, 0.0};
    const int num_h33 = (int)(sizeof(h33_vals) / sizeof(h33_vals[0]));
    const int trials = 30;
    const int n_pts = 80;

    for (int ih = 0; ih < num_h33; ++ih) {
        const double h33 = h33_vals[ih];
        /* Projective homography where w = 1.5e-3*x + 1.0e-3*y + h33 stays >= 0.375 on [150,650]^2 */
        const double H_gt[9] = {
            0.85,  0.10, 40.0,
           -0.08,  0.90, 25.0,
            1.5e-3, 1.0e-3, h33
        };

        for (int iv = 0; iv < 6; ++iv) {
            const Variant v = VARIANTS[iv];
            double rmse_vals[32];
            double mat_sum = 0.0;
            int ok_count = 0, fail_count = 0;

            for (int t = 0; t < trials; ++t) {
                BenchRng rng;
                brng_seed(&rng, 400000ULL + (uint64_t)ih * 500ULL + (uint64_t)t);
                MatchPair pairs[80];
                uint8_t gt_in[80];
                generate_synthetic_pairs(&rng, H_gt, n_pts, 0.0, 0.5,
                                         150.0, 650.0, 150.0, 650.0, pairs, gt_in);

                DltResult res;
                int ok = dlt_estimate(pairs, n_pts, v.solver, v.norm, &res) && res.success;
                double clean_rmse = ok
                    ? eval_clean_grid_rmse(res.H, H_gt, 150.0, 650.0, 150.0, 650.0)
                    : INFINITY;
                double merr = ok ? dlt_homography_matrix_err(res.H, H_gt) : INFINITY;

                if (!ok || !isfinite(clean_rmse) || clean_rmse > 500.0) {
                    ++fail_count;
                } else {
                    rmse_vals[ok_count++] = clean_rmse;
                    mat_sum += merr;
                }
            }

            double mean_rmse = NAN, med_rmse = NAN, mean_mat = NAN;
            if (ok_count > 0) {
                double s = 0.0;
                for (int i = 0; i < ok_count; ++i) s += rmse_vals[i];
                mean_rmse = s / ok_count;
                med_rmse  = median_of(rmse_vals, ok_count);
                mean_mat  = mat_sum / ok_count;
            }
            fprintf(fp, "%s,%d,%.6g,%d,%.6f,%.6f,%.6e,%.4f\n",
                    dlt_solver_name(v.solver), v.norm, h33, trials,
                    mean_rmse, med_rmse, mean_mat,
                    (double)fail_count / (double)trials);
        }
    }
    fclose(fp);
    return 1;
}

static int run_real_pair(const char *img1_path, const char *img2_path, const char *csv_path) {
    ImageRGB img1, img2;
    if (!cv_load_image(img1_path, 1400, &img1)) return 0;
    if (!cv_load_image(img2_path, 1400, &img2)) {
        cv_free_image(&img1);
        return 0;
    }

    MatchPair *matches = NULL;
    int count = 0;
    if (!cv_match_features(&img1, &img2, "sift", 0.75, 3000, &matches, &count) || count < 4) {
        fprintf(stderr, "[pano_bench] Failed to extract SIFT matches for %s & %s\n",
                img1_path, img2_path);
        free(matches);
        cv_free_image(&img1);
        cv_free_image(&img2);
        return 0;
    }

    FILE *fp = fopen(csv_path, "w");
    if (!fp) {
        free(matches);
        cv_free_image(&img1);
        cv_free_image(&img2);
        return 0;
    }
    fprintf(fp, "solver,norm,total_matches,inliers,inlier_ratio,fwd_rmse,"
                "sym_rmse,median_err,p95_err,cond_A,ransac_iters,time_ms,success\n");

    printf("[pano_bench] Real/image pair (%s vs %s): %d SIFT matches\n",
           img1_path, img2_path, count);

    for (int iv = 0; iv < 6; ++iv) {
        const Variant v = VARIANTS[iv];
        RansacConfig cfg = ransac_default_config(v.solver, v.norm);
        cfg.inlier_thresh_px = 3.0;
        cfg.max_iters = 2000;
        cfg.seed = 42;

        RansacResult res;
        int ok = ransac_estimate_homography(matches, count, &cfg, &res) && res.success;

        fprintf(fp, "%s,%d,%d,%d,%.4f,%.6f,%.6f,%.6f,%.6f,%.4e,%d,%.4f,%d\n",
                dlt_solver_name(v.solver), v.norm, count, res.num_inliers,
                count > 0 ? (double)res.num_inliers / (double)count : 0.0,
                ok ? res.inlier_stats.fwd_rmse : NAN,
                ok ? res.inlier_stats.sym_rmse : NAN,
                ok ? res.inlier_stats.median_err : NAN,
                ok ? res.inlier_stats.p95_err : NAN,
                ok ? res.cond_A : INFINITY,
                res.iterations_run, res.elapsed_ms, ok);

        printf("  %-4s norm=%d -> inliers=%4d/%d | sym_RMSE=%.3f px | cond(A)=%.2e | %.2f ms\n",
               dlt_solver_name(v.solver), v.norm, res.num_inliers, count,
               ok ? res.inlier_stats.sym_rmse : NAN,
               ok ? res.cond_A : INFINITY, res.elapsed_ms);

        ransac_free_result(&res);
    }

    fclose(fp);
    free(matches);
    cv_free_image(&img1);
    cv_free_image(&img2);
    return 1;
}

int main(int argc, char **argv) {
    const char *out_dir = "results/csv";
    const char *real_img1 = NULL;
    const char *real_img2 = NULL;
    const char *gen_synth_dir = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--out-dir") == 0 && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (strcmp(argv[i], "--real") == 0 && i + 2 < argc) {
            real_img1 = argv[++i];
            real_img2 = argv[++i];
        } else if (strcmp(argv[i], "--gen-synthetic") == 0 && i + 1 < argc) {
            gen_synth_dir = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            fprintf(stderr,
                    "Usage: %s [--gen-synthetic <dir>] [--out-dir <csv_dir>] [--real <img1> <img2>]\n",
                    argv[0]);
            return 0;
        }
    }

    if (gen_synth_dir) {
        if (!cv_generate_synthetic_campus(gen_synth_dir)) {
            fprintf(stderr, "Failed to generate synthetic campus images in %s\n", gen_synth_dir);
            return 1;
        }
        printf("[pano_bench] Generated synthetic campus dataset in %s\n", gen_synth_dir);
        if (argc == 3) {
            return 0;
        }
    }

    char path[1024];

    snprintf(path, sizeof(path), "%s/noise_sweep.csv", out_dir);
    printf("[pano_bench] Running noise sweep -> %s\n", path);
    if (!run_noise_sweep(path)) {
        fprintf(stderr, "Failed writing %s (ensure directory exists)\n", path);
        return 1;
    }

    snprintf(path, sizeof(path), "%s/outlier_sweep.csv", out_dir);
    printf("[pano_bench] Running outlier sweep -> %s\n", path);
    if (!run_outlier_sweep(path)) return 1;

    snprintf(path, sizeof(path), "%s/scale_sweep.csv", out_dir);
    printf("[pano_bench] Running coordinate scale sweep -> %s\n", path);
    if (!run_scale_sweep(path)) return 1;

    snprintf(path, sizeof(path), "%s/h33_stress.csv", out_dir);
    printf("[pano_bench] Running h33->0 stress test -> %s\n", path);
    if (!run_h33_stress(path)) return 1;

    if (real_img1 && real_img2) {
        snprintf(path, sizeof(path), "%s/real_pairs.csv", out_dir);
        printf("[pano_bench] Running image pair benchmark -> %s\n", path);
        if (!run_real_pair(real_img1, real_img2, path)) return 1;
    }

    printf("[pano_bench] All benchmarks completed.\n");
    return 0;
}

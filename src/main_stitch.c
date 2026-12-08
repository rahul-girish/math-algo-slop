#include "cv_bridge.h"
#include "dlt.h"
#include "ransac.h"
#include "stitcher.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s <img1> <img2> [img3 ...] -o <output.jpg> [options]\n"
            "Options:\n"
            "  -o <path>            Output stitched image path (required)\n"
            "  --solver svd|ata|pinv  DLT solver (default: svd)\n"
            "  --norm 1|0           Hartley coordinate normalization (default: 1)\n"
            "  --detector sift|orb  OpenCV feature detector (default: sift)\n"
            "  --max-dim <px>       Downscale input max dimension (default: 1400, 0=off)\n"
            "  --thresh <px>        RANSAC inlier threshold in px (default: 3.0)\n"
            "  --iters <N>          RANSAC max iterations (default: 2000)\n"
            "  --ratio <r>          Lowe ratio test threshold (default: 0.75)\n"
            "  --seed <S>           RANSAC PRNG seed (default: 42)\n"
            "  --matches-dir <dir>  Save match visualizations to <dir>/pair_k.jpg\n",
            prog);
}

static int parse_solver(const char *s, DltSolverType *out) {
    if (strcmp(s, "svd") == 0)  { *out = DLT_SOLVER_SVD;  return 1; }
    if (strcmp(s, "ata") == 0)  { *out = DLT_SOLVER_ATA;  return 1; }
    if (strcmp(s, "pinv") == 0) { *out = DLT_SOLVER_PINV; return 1; }
    return 0;
}

int main(int argc, char **argv) {
    const char *img_paths[32];
    int num_images = 0;
    const char *out_path = NULL;
    const char *matches_dir = NULL;
    const char *detector = "sift";
    DltSolverType solver = DLT_SOLVER_SVD;
    int normalize = 1;
    int max_dim = 1400;
    double thresh = 3.0;
    double ratio = 0.75;
    int max_iters = 2000;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) {
            if (!parse_solver(argv[++i], &solver)) {
                fprintf(stderr, "Unknown solver: %s\n", argv[i]);
                return 1;
            }
        } else if (strcmp(argv[i], "--norm") == 0 && i + 1 < argc) {
            normalize = atoi(argv[++i]) ? 1 : 0;
        } else if (strcmp(argv[i], "--detector") == 0 && i + 1 < argc) {
            detector = argv[++i];
        } else if (strcmp(argv[i], "--max-dim") == 0 && i + 1 < argc) {
            max_dim = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--thresh") == 0 && i + 1 < argc) {
            thresh = atof(argv[++i]);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            max_iters = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ratio") == 0 && i + 1 < argc) {
            ratio = atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--matches-dir") == 0 && i + 1 < argc) {
            matches_dir = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        } else {
            if (num_images < 32) {
                img_paths[num_images++] = argv[i];
            }
        }
    }

    if (num_images < 2 || !out_path) {
        print_usage(argv[0]);
        return 1;
    }

    printf("[pano_stitch] Loading %d images (max_dim=%d, detector=%s, solver=%s, norm=%d)\n",
           num_images, max_dim, detector, dlt_solver_name(solver), normalize);

    ImageRGB *images = (ImageRGB *)calloc((size_t)num_images, sizeof(ImageRGB));
    double *H_pairs = (double *)calloc((size_t)(num_images - 1) * 9U, sizeof(double));
    double *H_to_ref = (double *)calloc((size_t)num_images * 9U, sizeof(double));
    if (!images || !H_pairs || !H_to_ref) {
        fprintf(stderr, "Out of memory\n");
        free(images);
        free(H_pairs);
        free(H_to_ref);
        return 1;
    }

    for (int k = 0; k < num_images; ++k) {
        if (!cv_load_image(img_paths[k], max_dim, &images[k])) {
            for (int j = 0; j < k; ++j) cv_free_image(&images[j]);
            free(images);
            free(H_pairs);
            free(H_to_ref);
            return 1;
        }
        printf("  Image %d: %s (%dx%d)\n", k, img_paths[k], images[k].width, images[k].height);
    }

    for (int k = 0; k < num_images - 1; ++k) {
        MatchPair *matches = NULL;
        int count = 0;
        if (!cv_match_features(&images[k], &images[k + 1], detector, ratio, 3000,
                               &matches, &count) || count < 4) {
            fprintf(stderr, "Insufficient feature matches between image %d and %d (%d)\n",
                    k, k + 1, count);
            free(matches);
            for (int j = 0; j < num_images; ++j) cv_free_image(&images[j]);
            free(images);
            free(H_pairs);
            free(H_to_ref);
            return 1;
        }

        RansacConfig cfg = ransac_default_config(solver, normalize);
        cfg.inlier_thresh_px = thresh;
        cfg.max_iters = max_iters;
        cfg.seed = seed + (uint64_t)k;

        RansacResult res;
        if (!ransac_estimate_homography(matches, count, &cfg, &res) || !res.success) {
            fprintf(stderr, "RANSAC failed on pair (%d, %d)\n", k, k + 1);
            ransac_free_result(&res);
            free(matches);
            for (int j = 0; j < num_images; ++j) cv_free_image(&images[j]);
            free(images);
            free(H_pairs);
            free(H_to_ref);
            return 1;
        }

        memcpy(&H_pairs[k * 9], res.H, 9 * sizeof(double));
        printf("  Pair (%d -> %d): matches=%d | inliers=%d (%.1f%%) | iters=%d | "
               "cond(A)=%.2e | fwd_RMSE=%.3f px | sym_RMSE=%.3f px | time=%.2f ms\n",
               k, k + 1, count, res.num_inliers,
               100.0 * (double)res.num_inliers / (double)count,
               res.iterations_run, res.cond_A,
               res.inlier_stats.fwd_rmse, res.inlier_stats.sym_rmse, res.elapsed_ms);

        if (matches_dir) {
            char vis_path[1024];
            snprintf(vis_path, sizeof(vis_path), "%s/pair_%d_%d.jpg", matches_dir, k, k + 1);
            if (cv_draw_matches(&images[k], &images[k + 1], matches, res.inlier_mask,
                                count, vis_path)) {
                printf("    Saved match visualization: %s\n", vis_path);
            }
        }

        ransac_free_result(&res);
        free(matches);
    }

    if (!stitch_chain_homographies(H_pairs, num_images, H_to_ref)) {
        fprintf(stderr, "Failed to chain homographies to reference frame\n");
        for (int j = 0; j < num_images; ++j) cv_free_image(&images[j]);
        free(images);
        free(H_pairs);
        free(H_to_ref);
        return 1;
    }

    ImageRGB pano;
    if (!stitch_panorama(images, H_to_ref, num_images, 8192, &pano)) {
        fprintf(stderr, "Panorama warping/blending failed\n");
        for (int j = 0; j < num_images; ++j) cv_free_image(&images[j]);
        free(images);
        free(H_pairs);
        free(H_to_ref);
        return 1;
    }

    if (!cv_save_image(out_path, &pano)) {
        fprintf(stderr, "Failed to save panorama to %s\n", out_path);
        free(pano.data);
        for (int j = 0; j < num_images; ++j) cv_free_image(&images[j]);
        free(images);
        free(H_pairs);
        free(H_to_ref);
        return 1;
    }

    printf("[pano_stitch] Saved panorama %s (%dx%d)\n", out_path, pano.width, pano.height);

    free(pano.data);
    for (int j = 0; j < num_images; ++j) cv_free_image(&images[j]);
    free(images);
    free(H_pairs);
    free(H_to_ref);
    return 0;
}

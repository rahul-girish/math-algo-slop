#include "stitcher.h"
#include "linalg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

bool stitch_chain_homographies(const double *H_pair_list, int num_images,
                               double *H_to_ref_out) {
    if (!H_pair_list || !H_to_ref_out || num_images < 2) {
        return false;
    }

    const int ref = num_images / 2;
    double *H_ref = &H_to_ref_out[ref * 9];
    H_ref[0] = 1.0; H_ref[1] = 0.0; H_ref[2] = 0.0;
    H_ref[3] = 0.0; H_ref[4] = 1.0; H_ref[5] = 0.0;
    H_ref[6] = 0.0; H_ref[7] = 0.0; H_ref[8] = 1.0;

    /* Left side: k = ref - 1 down to 0: H_{k -> ref} = H_{k+1 -> ref} * H_{k -> k+1} */
    for (int k = ref - 1; k >= 0; --k) {
        const double *H_next_to_ref = &H_to_ref_out[(k + 1) * 9];
        const double *H_k_to_next = &H_pair_list[k * 9];
        mat3_mul(H_next_to_ref, H_k_to_next, &H_to_ref_out[k * 9]);
    }

    /* Right side: k = ref + 1 to num_images - 1: H_{k -> ref} = H_{k-1 -> ref} * inv(H_{k-1 -> k}) */
    for (int k = ref + 1; k < num_images; ++k) {
        const double *H_prev_to_ref = &H_to_ref_out[(k - 1) * 9];
        const double *H_prev_to_k = &H_pair_list[(k - 1) * 9];
        double H_k_to_prev[9];
        if (!mat3_inv(H_prev_to_k, H_k_to_prev)) {
            return false;
        }
        mat3_mul(H_prev_to_ref, H_k_to_prev, &H_to_ref_out[k * 9]);
    }

    return true;
}

static void bilinear_sample(const ImageRGB *img, double u, double v, double out[3]) {
    const int w = img->width;
    const int h = img->height;
    const int c = img->channels;

    int x0 = (int)floor(u);
    int y0 = (int)floor(v);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    int x1 = (x0 + 1 < w) ? (x0 + 1) : (w - 1);
    int y1 = (y0 + 1 < h) ? (y0 + 1) : (h - 1);

    const double fx = u - (double)x0;
    const double fy = v - (double)y0;
    const double w00 = (1.0 - fx) * (1.0 - fy);
    const double w10 = fx * (1.0 - fy);
    const double w01 = (1.0 - fx) * fy;
    const double w11 = fx * fy;

    const uint8_t *p00 = &img->data[(y0 * w + x0) * c];
    const uint8_t *p10 = &img->data[(y0 * w + x1) * c];
    const uint8_t *p01 = &img->data[(y1 * w + x0) * c];
    const uint8_t *p11 = &img->data[(y1 * w + x1) * c];

    for (int ch = 0; ch < 3; ++ch) {
        out[ch] = w00 * p00[ch] + w10 * p10[ch] + w01 * p01[ch] + w11 * p11[ch];
    }
}

bool stitch_panorama(const ImageRGB *images, const double *H_to_ref,
                     int num_images, int max_canvas_dim, ImageRGB *out_pano) {
    if (!images || !H_to_ref || num_images <= 0 || !out_pano) {
        return false;
    }
    memset(out_pano, 0, sizeof(*out_pano));

    const int cap_dim = (max_canvas_dim > 0) ? max_canvas_dim : 8192;

    double min_x = INFINITY, max_x = -INFINITY;
    double min_y = INFINITY, max_y = -INFINITY;

    double *H_inv_list = (double *)malloc((size_t)(num_images * 9) * sizeof(double));
    if (!H_inv_list) {
        return false;
    }

    for (int k = 0; k < num_images; ++k) {
        if (!images[k].data || images[k].width <= 1 || images[k].height <= 1 ||
            images[k].channels != 3) {
            free(H_inv_list);
            return false;
        }
        const double *H = &H_to_ref[k * 9];
        if (!mat3_inv(H, &H_inv_list[k * 9])) {
            free(H_inv_list);
            return false;
        }

        const double w = (double)(images[k].width - 1);
        const double h = (double)(images[k].height - 1);
        const double corners[4][2] = {
            {0.0, 0.0}, {w, 0.0}, {w, h}, {0.0, h}
        };

        for (int c = 0; c < 4; ++c) {
            const double cw = H[6] * corners[c][0] + H[7] * corners[c][1] + H[8];
            if (!isfinite(cw) || cw <= 1e-4) {
                fprintf(stderr,
                        "[stitch_panorama] Image %d corner %d has invalid projective w=%.6g\n",
                        k, c, cw);
                free(H_inv_list);
                return false;
            }
            const double px = (H[0] * corners[c][0] + H[1] * corners[c][1] + H[2]) / cw;
            const double py = (H[3] * corners[c][0] + H[4] * corners[c][1] + H[5]) / cw;
            if (!isfinite(px) || !isfinite(py)) {
                free(H_inv_list);
                return false;
            }
            if (px < min_x) min_x = px;
            if (px > max_x) max_x = px;
            if (py < min_y) min_y = py;
            if (py > max_y) max_y = py;
        }
    }

    const double raw_w = ceil(max_x) - floor(min_x) + 1.0;
    const double raw_h = ceil(max_y) - floor(min_y) + 1.0;
    if (!isfinite(raw_w) || !isfinite(raw_h) || raw_w <= 1.0 || raw_h <= 1.0 ||
        raw_w > 1e6 || raw_h > 1e6) {
        fprintf(stderr, "[stitch_panorama] Degenerate canvas bounds: %.1f x %.1f\n", raw_w, raw_h);
        free(H_inv_list);
        return false;
    }

    double canvas_scale = 1.0;
    const double max_raw = (raw_w > raw_h) ? raw_w : raw_h;
    if (max_raw > (double)cap_dim) {
        canvas_scale = (double)cap_dim / max_raw;
        fprintf(stderr,
                "[stitch_panorama] Warning: scaling canvas %.0fx%.0f by %.3f to fit max_dim=%d\n",
                raw_w, raw_h, canvas_scale, cap_dim);
    }

    const int out_w = (int)ceil(raw_w * canvas_scale);
    const int out_h = (int)ceil(raw_h * canvas_scale);
    const double origin_x = floor(min_x);
    const double origin_y = floor(min_y);

    uint8_t *out_buf = (uint8_t *)calloc((size_t)out_w * (size_t)out_h * 3U, sizeof(uint8_t));
    if (!out_buf) {
        free(H_inv_list);
        return false;
    }

    double *ramps = (double *)malloc((size_t)num_images * sizeof(double));
    if (!ramps) {
        free(out_buf);
        free(H_inv_list);
        return false;
    }
    for (int k = 0; k < num_images; ++k) {
        const double min_side = (double)(images[k].width < images[k].height
                                         ? images[k].width : images[k].height);
        ramps[k] = fmax(8.0, 0.15 * min_side);
    }

    const double inv_scale = 1.0 / canvas_scale;
    for (int Y = 0; Y < out_h; ++Y) {
        const double wy = origin_y + (double)Y * inv_scale;
        uint8_t *row_ptr = &out_buf[(size_t)Y * (size_t)out_w * 3U];

        for (int X = 0; X < out_w; ++X) {
            const double wx = origin_x + (double)X * inv_scale;

            double sum_c[3] = {0.0, 0.0, 0.0};
            double sum_w = 0.0;

            for (int k = 0; k < num_images; ++k) {
                const double *Hi = &H_inv_list[k * 9];
                const double denom = Hi[6] * wx + Hi[7] * wy + Hi[8];
                if (denom <= 1e-6) {
                    continue;
                }
                const double u = (Hi[0] * wx + Hi[1] * wy + Hi[2]) / denom;
                const double v = (Hi[3] * wx + Hi[4] * wy + Hi[5]) / denom;

                const double w_lim = (double)(images[k].width - 1);
                const double h_lim = (double)(images[k].height - 1);
                if (u >= 0.0 && u <= w_lim && v >= 0.0 && v <= h_lim) {
                    const double dx = fmin(u, w_lim - u);
                    const double dy = fmin(v, h_lim - v);
                    const double edge_dist = fmin(dx, dy);
                    double weight = edge_dist / ramps[k];
                    if (weight > 1.0) weight = 1.0;
                    if (weight < 1e-4) weight = 1e-4;

                    double sample[3];
                    bilinear_sample(&images[k], u, v, sample);
                    sum_c[0] += weight * sample[0];
                    sum_c[1] += weight * sample[1];
                    sum_c[2] += weight * sample[2];
                    sum_w += weight;
                }
            }

            if (sum_w > 0.0) {
                const double inv_w = 1.0 / sum_w;
                for (int ch = 0; ch < 3; ++ch) {
                    long val = lround(sum_c[ch] * inv_w);
                    if (val < 0) val = 0;
                    if (val > 255) val = 255;
                    row_ptr[X * 3 + ch] = (uint8_t)val;
                }
            }
        }
    }

    free(ramps);
    free(H_inv_list);

    out_pano->width = out_w;
    out_pano->height = out_h;
    out_pano->channels = 3;
    out_pano->data = out_buf;
    return true;
}

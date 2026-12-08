#ifndef PANO_CV_BRIDGE_H
#define PANO_CV_BRIDGE_H

#include "dlt.h"
#include "stitcher.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Load a color image from disk via OpenCV (BGR 8-bit 3-channel).
 * If max_dim > 0 and max(w, h) > max_dim, downscales preserving aspect ratio.
 * Free out->data with cv_free_image().
 */
bool cv_load_image(const char *path, int max_dim, ImageRGB *out);

/** Save an ImageRGB buffer to disk (format inferred from extension). */
bool cv_save_image(const char *path, const ImageRGB *img);

/** Free image pixel buffer allocated by cv_load_image or stitch_panorama. */
void cv_free_image(ImageRGB *img);

/**
 * Detect and match keypoints between img1 and img2 using OpenCV ONLY for
 * feature detection/description/matching (no homography estimation).
 *
 * - detector_name: "sift" (default) or "orb"
 * - ratio_thresh:  Lowe's ratio test threshold (e.g. 0.75)
 * - max_features:  maximum keypoints per image (e.g. 2500)
 *
 * Allocates *out_matches via malloc; caller frees with free(*out_matches).
 */
bool cv_match_features(const ImageRGB *img1, const ImageRGB *img2,
                       const char *detector_name, double ratio_thresh,
                       int max_features, MatchPair **out_matches, int *out_count);

/**
 * Render a side-by-side visualization of matches (inliers green, outliers red).
 * If inlier_mask is NULL, draws all matches in cyan.
 */
bool cv_draw_matches(const ImageRGB *img1, const ImageRGB *img2,
                     const MatchPair *matches, const uint8_t *inlier_mask,
                     int count, const char *out_path);

/**
 * Generate a 3-view synthetic campus courtyard sequence (cam_0.jpg, cam_1.jpg,
 * cam_2.jpg) plus ground_truth.txt in out_dir using known analytical homographies.
 */
bool cv_generate_synthetic_campus(const char *out_dir);

#ifdef __cplusplus
}
#endif

#endif /* PANO_CV_BRIDGE_H */

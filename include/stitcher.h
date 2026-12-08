#ifndef PANO_STITCHER_H
#define PANO_STITCHER_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Owned 24-bit 3-channel image buffer (row-major, packed BGR/RGB matching
 * OpenCV CV_8UC3 byte order).
 */
typedef struct {
    int width;
    int height;
    int channels; /* Always 3 for color images */
    uint8_t *data;
} ImageRGB;

/**
 * Chain pairwise homographies H_{k -> k+1} (array of num_images - 1 3x3 matrices,
 * i.e. 9*(num_images-1) doubles) into global homographies H_{k -> ref} mapping
 * each image into the center reference frame (ref = num_images / 2).
 *
 * H_to_ref_out must hold 9 * num_images doubles.
 */
bool stitch_chain_homographies(const double *H_pair_list, int num_images,
                               double *H_to_ref_out);

/**
 * Inverse-warp and distance-to-edge feather-blend num_images images into a
 * single stitched panorama using pure C11 bilinear interpolation.
 *
 * - H_to_ref: 9 * num_images doubles (H_{k -> ref} for k = 0..num_images-1).
 * - max_canvas_dim: safety cap on width/height (e.g. 8192); scales down if larger.
 *
 * Allocates out_pano->data via malloc (free with free(out_pano->data)).
 */
bool stitch_panorama(const ImageRGB *images, const double *H_to_ref,
                     int num_images, int max_canvas_dim, ImageRGB *out_pano);

#ifdef __cplusplus
}
#endif

#endif /* PANO_STITCHER_H */

#include "cv_bridge.h"

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

cv::Mat wrap_imagergb(const ImageRGB *img) {
    return cv::Mat(img->height, img->width, CV_8UC3, img->data);
}

void draw_brick_wall(cv::Mat &canvas, int x0, int y0, int w, int h,
                     cv::Scalar base_col, cv::Scalar mortar_col) {
    cv::rectangle(canvas, cv::Rect(x0, y0, w, h), base_col, cv::FILLED);
    const int bh = 18;
    const int bw = 42;
    for (int y = y0; y < y0 + h; y += bh) {
        cv::line(canvas, cv::Point(x0, y), cv::Point(x0 + w, y), mortar_col, 1);
        int offset = ((y / bh) % 2) * (bw / 2);
        for (int x = x0 + offset; x < x0 + w; x += bw) {
            int y_end = std::min(y + bh, y0 + h);
            cv::line(canvas, cv::Point(x, y), cv::Point(x, y_end), mortar_col, 1);
        }
    }
}

void draw_window_grid(cv::Mat &canvas, int x0, int y0, int cols, int rows,
                      int win_w, int win_h, int gap_x, int gap_y) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int wx = x0 + c * (win_w + gap_x);
            int wy = y0 + r * (win_h + gap_y);
            cv::rectangle(canvas, cv::Rect(wx - 3, wy - 3, win_w + 6, win_h + 6),
                          cv::Scalar(210, 215, 220), 2);
            cv::rectangle(canvas, cv::Rect(wx, wy, win_w, win_h),
                          cv::Scalar(65, 55, 45), cv::FILLED);
            /* Reflective sky tint + mullions */
            cv::rectangle(canvas, cv::Rect(wx + 2, wy + 2, win_w / 2 - 3, win_h / 2 - 3),
                          cv::Scalar(145, 115, 85), cv::FILLED);
            cv::line(canvas, cv::Point(wx + win_w / 2, wy),
                     cv::Point(wx + win_w / 2, wy + win_h), cv::Scalar(200, 200, 200), 2);
            cv::line(canvas, cv::Point(wx, wy + win_h / 2),
                     cv::Point(wx + win_w, wy + win_h / 2), cv::Scalar(200, 200, 200), 2);
        }
    }
}

void draw_tree(cv::Mat &canvas, int cx, int base_y, int trunk_h, int crown_r, cv::RNG &rng) {
    cv::rectangle(canvas, cv::Rect(cx - 12, base_y - trunk_h, 24, trunk_h),
                  cv::Scalar(42, 58, 82), cv::FILLED);
    for (int i = 0; i < 45; ++i) {
        int ox = rng.uniform(-crown_r, crown_r + 1);
        int oy = rng.uniform(-crown_r, crown_r / 2 + 1);
        if (ox * ox + oy * oy <= crown_r * crown_r) {
            int rad = rng.uniform(12, 26);
            int g = rng.uniform(85, 155);
            int b = rng.uniform(25, 65);
            int r = rng.uniform(25, 65);
            cv::circle(canvas, cv::Point(cx + ox, base_y - trunk_h - crown_r / 2 + oy),
                       rad, cv::Scalar(b, g, r), cv::FILLED);
        }
    }
}

void mat3_invert_cpp(const double H[9], double H_inv[9]) {
    cv::Mat M(3, 3, CV_64F, const_cast<double *>(H));
    cv::Mat Minv = M.inv();
    std::memcpy(H_inv, Minv.ptr<double>(), 9 * sizeof(double));
}

void mat3_mul_cpp(const double A[9], const double B[9], double C[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j]
                         + A[i * 3 + 1] * B[1 * 3 + j]
                         + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

} /* namespace */

extern "C" {

bool cv_load_image(const char *path, int max_dim, ImageRGB *out) {
    if (!path || !out) return false;
    std::memset(out, 0, sizeof(*out));

    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::fprintf(stderr, "[cv_load_image] Failed to read image: %s\n", path);
        return false;
    }

    if (max_dim > 0) {
        int cur_max = std::max(img.cols, img.rows);
        if (cur_max > max_dim) {
            double scale = static_cast<double>(max_dim) / static_cast<double>(cur_max);
            int nw = std::max(1, static_cast<int>(std::lround(img.cols * scale)));
            int nh = std::max(1, static_cast<int>(std::lround(img.rows * scale)));
            cv::Mat resized;
            cv::resize(img, resized, cv::Size(nw, nh), 0.0, 0.0, cv::INTER_AREA);
            img = resized;
        }
    }

    if (!img.isContinuous()) {
        img = img.clone();
    }

    size_t bytes = static_cast<size_t>(img.cols) * static_cast<size_t>(img.rows) * 3U;
    uint8_t *buf = static_cast<uint8_t *>(std::malloc(bytes));
    if (!buf) return false;
    std::memcpy(buf, img.data, bytes);

    out->width = img.cols;
    out->height = img.rows;
    out->channels = 3;
    out->data = buf;
    return true;
}

bool cv_save_image(const char *path, const ImageRGB *img) {
    if (!path || !img || !img->data || img->width <= 0 || img->height <= 0) {
        return false;
    }
    cv::Mat mat = wrap_imagergb(img);
    return cv::imwrite(path, mat);
}

void cv_free_image(ImageRGB *img) {
    if (img) {
        std::free(img->data);
        img->data = nullptr;
        img->width = 0;
        img->height = 0;
        img->channels = 0;
    }
}

bool cv_match_features(const ImageRGB *img1, const ImageRGB *img2,
                       const char *detector_name, double ratio_thresh,
                       int max_features, MatchPair **out_matches, int *out_count) {
    if (!img1 || !img2 || !img1->data || !img2->data || !out_matches || !out_count) {
        return false;
    }
    *out_matches = nullptr;
    *out_count = 0;

    cv::Mat g1, g2;
    cv::cvtColor(wrap_imagergb(img1), g1, cv::COLOR_BGR2GRAY);
    cv::cvtColor(wrap_imagergb(img2), g2, cv::COLOR_BGR2GRAY);

    std::string det_str = detector_name ? detector_name : "sift";
    for (char &ch : det_str) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));

    std::vector<cv::KeyPoint> kp1, kp2;
    cv::Mat desc1, desc2;
    int norm_type = cv::NORM_L2;

    if (det_str == "orb") {
        auto orb = cv::ORB::create(max_features > 0 ? max_features : 3000);
        orb->detectAndCompute(g1, cv::noArray(), kp1, desc1);
        orb->detectAndCompute(g2, cv::noArray(), kp2, desc2);
        norm_type = cv::NORM_HAMMING;
    } else {
        auto sift = cv::SIFT::create(max_features > 0 ? max_features : 2500);
        sift->detectAndCompute(g1, cv::noArray(), kp1, desc1);
        sift->detectAndCompute(g2, cv::noArray(), kp2, desc2);
        norm_type = cv::NORM_L2;
    }

    if (desc1.empty() || desc2.empty() || kp1.size() < 4 || kp2.size() < 4) {
        return false;
    }

    cv::BFMatcher matcher(norm_type);
    std::vector<std::vector<cv::DMatch>> knn_matches;
    matcher.knnMatch(desc1, desc2, knn_matches, 2);

    const double ratio = (ratio_thresh > 0.0 && ratio_thresh < 1.0) ? ratio_thresh : 0.75;
    std::vector<MatchPair> good;
    good.reserve(knn_matches.size());

    for (const auto &m : knn_matches) {
        if (m.size() >= 2 && m[0].distance < ratio * m[1].distance) {
            MatchPair p;
            p.src.x = kp1[m[0].queryIdx].pt.x;
            p.src.y = kp1[m[0].queryIdx].pt.y;
            p.dst.x = kp2[m[0].trainIdx].pt.x;
            p.dst.y = kp2[m[0].trainIdx].pt.y;
            good.push_back(p);
        }
    }

    if (good.empty()) {
        return false;
    }

    MatchPair *arr = static_cast<MatchPair *>(std::malloc(good.size() * sizeof(MatchPair)));
    if (!arr) return false;
    std::memcpy(arr, good.data(), good.size() * sizeof(MatchPair));
    *out_matches = arr;
    *out_count = static_cast<int>(good.size());
    return true;
}

bool cv_draw_matches(const ImageRGB *img1, const ImageRGB *img2,
                     const MatchPair *matches, const uint8_t *inlier_mask,
                     int count, const char *out_path) {
    if (!img1 || !img2 || !matches || count <= 0 || !out_path) {
        return false;
    }

    cv::Mat m1 = wrap_imagergb(img1);
    cv::Mat m2 = wrap_imagergb(img2);
    int out_h = std::max(m1.rows, m2.rows);
    int out_w = m1.cols + m2.cols;

    cv::Mat canvas(out_h, out_w, CV_8UC3, cv::Scalar(20, 20, 20));
    m1.copyTo(canvas(cv::Rect(0, 0, m1.cols, m1.rows)));
    m2.copyTo(canvas(cv::Rect(m1.cols, 0, m2.cols, m2.rows)));

    /* Draw outliers first (thin dim red), then inliers on top (bright green) */
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < count; ++i) {
            int is_inlier = inlier_mask ? inlier_mask[i] : 1;
            if ((pass == 0 && is_inlier) || (pass == 1 && !is_inlier)) continue;

            cv::Point2f p1(static_cast<float>(matches[i].src.x),
                           static_cast<float>(matches[i].src.y));
            cv::Point2f p2(static_cast<float>(matches[i].dst.x + m1.cols),
                           static_cast<float>(matches[i].dst.y));

            cv::Scalar col = inlier_mask
                ? (is_inlier ? cv::Scalar(60, 230, 80) : cv::Scalar(50, 50, 210))
                : cv::Scalar(230, 200, 50);
            int thick = is_inlier ? 1 : 1;
            cv::line(canvas, p1, p2, col, thick, cv::LINE_AA);
            cv::circle(canvas, p1, 3, col, -1, cv::LINE_AA);
            cv::circle(canvas, p2, 3, col, -1, cv::LINE_AA);
        }
    }

    return cv::imwrite(out_path, canvas);
}

bool cv_generate_synthetic_campus(const char *out_dir) {
    if (!out_dir) return false;
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    const int W = 2400;
    const int H = 900;
    cv::Mat world(H, W, CV_8UC3);

    /* Sky gradient */
    for (int y = 0; y < H; ++y) {
        double t = static_cast<double>(y) / 560.0;
        t = std::min(1.0, std::max(0.0, t));
        cv::Vec3b col(
            static_cast<uint8_t>(235 - 55 * t),
            static_cast<uint8_t>(185 - 35 * t),
            static_cast<uint8_t>(115 + 40 * t)
        );
        world.row(y).setTo(col);
    }

    /* Clouds with soft texture */
    cv::RNG rng(20261208ULL);
    for (int c = 0; c < 18; ++c) {
        int cx = rng.uniform(100, W - 100);
        int cy = rng.uniform(55, 220);
        for (int k = 0; k < 8; ++k) {
            cv::circle(world, cv::Point(cx + rng.uniform(-70, 70), cy + rng.uniform(-18, 18)),
                       rng.uniform(22, 48), cv::Scalar(248, 245, 240), cv::FILLED);
        }
    }

    /* Distant campus hills */
    std::vector<cv::Point> hills;
    hills.emplace_back(0, 560);
    for (int x = 0; x <= W; x += 60) {
        int hy = 460 + static_cast<int>(32.0 * std::sin(x * 0.0045) + 18.0 * std::cos(x * 0.011));
        hills.emplace_back(x, hy);
    }
    hills.emplace_back(W, 560);
    cv::fillPoly(world, hills, cv::Scalar(95, 118, 92));

    /* Courtyard paved plaza & perspective stone tiles */
    cv::rectangle(world, cv::Rect(0, 560, W, H - 560), cv::Scalar(162, 166, 170), cv::FILLED);
    for (int y = 560; y < H; y += 28) {
        cv::line(world, cv::Point(0, y), cv::Point(W, y), cv::Scalar(125, 128, 132), 2);
    }
    for (int x = -400; x <= W + 400; x += 75) {
        cv::line(world, cv::Point(x, 560), cv::Point(x + (x - W / 2) / 3, H),
                 cv::Scalar(128, 132, 136), 2);
    }

    /* Left Building: Engineering Hall */
    draw_brick_wall(world, 90, 230, 680, 350, cv::Scalar(76, 86, 152), cv::Scalar(145, 148, 155));
    cv::rectangle(world, cv::Rect(75, 210, 710, 24), cv::Scalar(195, 198, 202), cv::FILLED);
    draw_window_grid(world, 135, 270, 6, 3, 62, 72, 34, 24);
    cv::rectangle(world, cv::Rect(250, 505, 360, 44), cv::Scalar(225, 228, 232), cv::FILLED);
    cv::rectangle(world, cv::Rect(250, 505, 360, 44), cv::Scalar(40, 40, 45), 2);
    cv::putText(world, "ENGINEERING HALL", cv::Point(272, 536),
                cv::FONT_HERSHEY_SIMPLEX, 0.95, cv::Scalar(35, 35, 45), 2, cv::LINE_AA);

    /* Center Clock Tower & Central Library (spans cam_0/cam_1/cam_2 overlaps!) */
    draw_brick_wall(world, 840, 170, 680, 410, cv::Scalar(92, 114, 158), cv::Scalar(165, 168, 172));
    /* Tower spire */
    draw_brick_wall(world, 1080, 65, 200, 125, cv::Scalar(84, 106, 152), cv::Scalar(165, 168, 172));
    std::vector<cv::Point> roof = {{1060, 68}, {1180, 12}, {1300, 68}};
    cv::fillPoly(world, roof, cv::Scalar(58, 72, 62));
    cv::circle(world, cv::Point(1180, 125), 44, cv::Scalar(235, 235, 235), cv::FILLED);
    cv::circle(world, cv::Point(1180, 125), 44, cv::Scalar(40, 40, 45), 3);
    for (int a = 0; a < 12; ++a) {
        double ang = a * (CV_PI / 6.0);
        cv::Point p_out(1180 + static_cast<int>(38 * std::cos(ang)),
                        125 + static_cast<int>(38 * std::sin(ang)));
        cv::Point p_in(1180 + static_cast<int>(30 * std::cos(ang)),
                       125 + static_cast<int>(30 * std::sin(ang)));
        cv::line(world, p_in, p_out, cv::Scalar(35, 35, 40), 2);
    }
    cv::line(world, cv::Point(1180, 125), cv::Point(1180, 96), cv::Scalar(25, 25, 30), 3);
    cv::line(world, cv::Point(1180, 125), cv::Point(1204, 134), cv::Scalar(25, 25, 30), 2);

    draw_window_grid(world, 880, 225, 6, 3, 64, 76, 36, 26);
    /* Arched entrance */
    cv::rectangle(world, cv::Rect(1125, 465, 110, 115), cv::Scalar(45, 40, 35), cv::FILLED);
    cv::ellipse(world, cv::Point(1180, 465), cv::Size(55, 40), 0, 180, 360,
                cv::Scalar(45, 40, 35), cv::FILLED);
    cv::rectangle(world, cv::Rect(985, 515, 390, 46), cv::Scalar(235, 235, 238), cv::FILLED);
    cv::putText(world, "CENTRAL LIBRARY", cv::Point(1035, 547),
                cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(30, 35, 55), 2, cv::LINE_AA);

    /* Right Building: Math & Algo Lab */
    draw_brick_wall(world, 1600, 220, 710, 360, cv::Scalar(135, 138, 148), cv::Scalar(95, 98, 106));
    cv::rectangle(world, cv::Rect(1585, 200, 740, 22), cv::Scalar(75, 80, 88), cv::FILLED);
    draw_window_grid(world, 1645, 260, 6, 3, 66, 72, 36, 24);
    cv::rectangle(world, cv::Rect(1750, 505, 410, 44), cv::Scalar(232, 232, 226), cv::FILLED);
    cv::putText(world, "MATH & ALGO LAB", cv::Point(1795, 536),
                cv::FONT_HERSHEY_SIMPLEX, 0.95, cv::Scalar(30, 40, 35), 2, cv::LINE_AA);

    /* Campus trees & textured planters */
    draw_tree(world, 795, 610, 95, 68, rng);
    draw_tree(world, 1555, 615, 95, 72, rng);
    draw_tree(world, 50, 620, 85, 55, rng);
    draw_tree(world, 2345, 620, 85, 55, rng);

    /* Subtle high-frequency cobblestone / facade micro-texture for SIFT */
    cv::Mat noise(H, W, CV_16SC3);
    rng.fill(noise, cv::RNG::NORMAL, cv::Scalar(0, 0, 0), cv::Scalar(5.0, 5.0, 5.0));
    cv::Mat world16;
    world.convertTo(world16, CV_16SC3);
    world16 += noise;
    world16.convertTo(world, CV_8UC3);

    /*
     * Define 3 overlapping camera views (1000 x 750) via analytical H_{cam_k -> world}:
     *   cam_0 covers roughly x in [120, 1120]
     *   cam_1 covers roughly x in [700, 1700]  (~42% overlap with cam_0 & cam_2)
     *   cam_2 covers roughly x in [1280, 2280]
     */
    const int cw = 1000, ch = 750;
    const double H_cam_to_world[3][9] = {
        {
            0.985, -0.025, 130.0,
            0.018,  0.990,  75.0,
           -9.0e-5, 2.0e-5, 1.0
        },
        {
            1.000,  0.000, 700.0,
            0.000,  1.000,  75.0,
            0.000,  0.000,  1.0
        },
        {
            0.975,  0.022, 1295.0,
           -0.016,  0.988,   80.0,
            9.5e-5, -1.5e-5, 1.0
        }
    };

    const double gain[3] = {0.97, 1.00, 1.03};
    std::string dir_str(out_dir);

    for (int k = 0; k < 3; ++k) {
        double H_world_to_cam[9];
        mat3_invert_cpp(H_cam_to_world[k], H_world_to_cam);
        cv::Mat M(3, 3, CV_64F, H_world_to_cam);
        cv::Mat cam;
        cv::warpPerspective(world, cam, M, cv::Size(cw, ch), cv::INTER_LINEAR,
                            cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

        /* Mild exposure + sensor noise */
        cv::Mat cam_noisy;
        cam.convertTo(cam_noisy, CV_16SC3, gain[k], 0.0);
        cv::Mat n_cam(ch, cw, CV_16SC3);
        rng.fill(n_cam, cv::RNG::NORMAL, cv::Scalar(0, 0, 0), cv::Scalar(1.5, 1.5, 1.5));
        cam_noisy += n_cam;
        cam_noisy.convertTo(cam, CV_8UC3);

        std::string img_path = dir_str + "/cam_" + std::to_string(k) + ".jpg";
        if (!cv::imwrite(img_path, cam, {cv::IMWRITE_JPEG_QUALITY, 95})) {
            return false;
        }
    }

    /* Ground truth pairwise homographies: H_{0->1} = inv(H_1w) * H_0w, H_{1->2} = inv(H_2w) * H_1w */
    double H1_inv[9], H2_inv[9], H01[9], H12[9];
    mat3_invert_cpp(H_cam_to_world[1], H1_inv);
    mat3_invert_cpp(H_cam_to_world[2], H2_inv);
    mat3_mul_cpp(H1_inv, H_cam_to_world[0], H01);
    mat3_mul_cpp(H2_inv, H_cam_to_world[1], H12);
    for (int i = 0; i < 9; ++i) H01[i] /= H01[8];
    for (int i = 0; i < 9; ++i) H12[i] /= H12[8];

    std::ofstream gt(dir_str + "/ground_truth.txt");
    if (!gt.is_open()) return false;
    gt << "# Ground truth pairwise homographies (normalized so h33 = 1)\n";
    gt << "H_0_to_1:\n";
    for (int r = 0; r < 3; ++r) {
        gt << H01[r * 3 + 0] << " " << H01[r * 3 + 1] << " " << H01[r * 3 + 2] << "\n";
    }
    gt << "\nH_1_to_2:\n";
    for (int r = 0; r < 3; ++r) {
        gt << H12[r * 3 + 0] << " " << H12[r * 3 + 1] << " " << H12[r * 3 + 2] << "\n";
    }
    return true;
}

} /* extern "C" */

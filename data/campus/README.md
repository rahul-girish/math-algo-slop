# Campus Phone Photos Directory

Drop your overlapping phone photos of campus here (e.g. `img_01.jpg`, `img_02.jpg`, `img_03.jpg`, ordered left-to-right).

## Tips for Clean Phone Panoramas (Planar Homography Model)
1. **Rotate in place:** Stand in one spot and pivot the phone around the camera lens rather than stepping sideways (reduces 3D parallax).
2. **30%–50% overlap:** Ensure adjacent photos share plenty of textured architectural features (brickwork, windows, signs, paved tiles).
3. **Lock focus & exposure:** Tap and hold on your phone screen to lock AE/AF before panning so brightness stays uniform across seams.
4. **Prefer planar/distant scenes:** Building facades and courtyards fit the $3 \times 3$ homography model much better than close-up foreground poles or bushes.

## Commands to Run on Your Campus Photos
```bash
# 1. Stitch 2 or more ordered campus photos (downscaled to max 1400px for speed)
./build/pano_stitch data/campus/img_01.jpg data/campus/img_02.jpg data/campus/img_03.jpg \
    -o results/campus_pano.jpg --solver svd --norm 1 --matches-dir results/matches

# 2. Run the full 6-variant benchmark including your real photo pair
./build/pano_bench --out-dir results/csv --real data/campus/img_01.jpg data/campus/img_02.jpg

# 3. Regenerate all 4 comparison plots
MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_results.py --csv-dir results/csv --out-dir results/plots
```

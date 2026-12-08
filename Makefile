.PHONY: all build test synthetic bench plots stitch-synthetic clean

BUILD_DIR := build
RESULTS_DIR := results
CSV_DIR := $(RESULTS_DIR)/csv
PLOTS_DIR := $(RESULTS_DIR)/plots
SYNTH_DIR := data/synthetic_campus
MATCHES_DIR := $(RESULTS_DIR)/matches

all: build

build:
	cmake -B $(BUILD_DIR)
	cmake --build $(BUILD_DIR) -j

test: build
	./$(BUILD_DIR)/test_core

synthetic: build
	./$(BUILD_DIR)/pano_bench --gen-synthetic $(SYNTH_DIR)

bench: synthetic
	mkdir -p $(CSV_DIR)
	./$(BUILD_DIR)/pano_bench --out-dir $(CSV_DIR) --real $(SYNTH_DIR)/cam_0.jpg $(SYNTH_DIR)/cam_1.jpg

plots: bench
	mkdir -p $(PLOTS_DIR)
	MPLCONFIGDIR=/tmp/mpl python3 scripts/plot_results.py --csv-dir $(CSV_DIR) --out-dir $(PLOTS_DIR)

stitch-synthetic: synthetic
	mkdir -p $(MATCHES_DIR)
	./$(BUILD_DIR)/pano_stitch $(SYNTH_DIR)/cam_0.jpg $(SYNTH_DIR)/cam_1.jpg $(SYNTH_DIR)/cam_2.jpg \
		-o $(RESULTS_DIR)/synthetic_campus_pano.jpg --solver svd --norm 1 --matches-dir $(MATCHES_DIR)

clean:
	rm -rf $(BUILD_DIR) $(RESULTS_DIR) $(SYNTH_DIR)

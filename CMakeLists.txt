cmake_minimum_required(VERSION 3.16)
project(pano_dlt LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -O2)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc features2d)

# Pure C11 core library: zero OpenCV dependency
add_library(pano_core STATIC
    src/linalg.c
    src/dlt.c
    src/ransac.c
    src/stitcher.c
)
target_include_directories(pano_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pano_core PUBLIC m)

# Minimal C++17 OpenCV wrapper behind pure C header
add_library(pano_cv STATIC
    src/cv_bridge.cpp
)
target_include_directories(pano_cv PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(pano_cv PUBLIC ${OpenCV_LIBS})

# Pure C11 unit test binary (links ONLY pano_core + m)
add_executable(test_core tests/test_core.c)
target_link_libraries(test_core PRIVATE pano_core m)

# Panorama stitcher CLI
add_executable(pano_stitch src/main_stitch.c)
target_link_libraries(pano_stitch PRIVATE pano_core pano_cv m)

# Benchmark suite CLI
add_executable(pano_bench src/main_bench.c)
target_link_libraries(pano_bench PRIVATE pano_core pano_cv m)

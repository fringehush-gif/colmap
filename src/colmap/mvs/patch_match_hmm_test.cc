// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/image.h"
#include "colmap/mvs/patch_match.h"
#include "colmap/sensor/bitmap.h"

#include <cmath>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(PatchMatchHmm, CountsEachEmissionOnce) {
  int num_devices = 0;
  const cudaError_t status = cudaGetDeviceCount(&num_devices);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      (status == cudaSuccess && num_devices == 0)) {
    GTEST_SKIP() << "CUDA device unavailable: " << cudaGetErrorString(status);
  }
  ASSERT_EQ(status, cudaSuccess) << cudaGetErrorString(status);

  const float K[9] = {8, 0, 0.5f, 0, 11, 0.5f, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const float T_ref[3] = {0, 0, 0};
  const float T_src[3] = {-0.1f, 0, 0};
  std::vector<Image> images;
  images.emplace_back("reference", 2, 2, K, R, T_ref);
  images.emplace_back("source", 2, 2, K, R, T_src);
  for (Image& image : images) {
    Bitmap bitmap(2, 2, false);
    bitmap.Fill(BitmapColor<uint8_t>(0));
    image.SetBitmap(std::move(bitmap));
  }

  PatchMatch::Problem problem;
  problem.images = &images;
  problem.ref_image_idx = 0;
  problem.src_image_idxs = {1};
  PatchMatchOptions options;
  options.gpu_index = "0";
  options.depth_min = 1;
  options.depth_max = 3.5f;
  options.window_radius = 5;
  options.window_step = 1;
  options.sigma_spatial = 3;
  options.ncc_sigma = 1.2f;
  options.num_iterations = 1;
  options.num_samples = 1;
  options.geom_consistency = false;
  options.filter = false;
  PatchMatch patch_match(options, problem);
  patch_match.Run();

  // Every row and column of the flat image has two equal NCC costs of 2.
  // Sum the four state-pair weights. Both pixels have the same marginal,
  // so successive rotations and probability blends preserve this value.
  const double sigma = options.ncc_sigma;
  const double integral =
      sigma * std::sqrt(std::acos(-1.0) / 2) * std::erf(std::sqrt(2.0) / sigma);
  const double emission = std::exp(-2 / (sigma * sigma)) / integral;
  const double stay = 0.99999f;
  const double mixed = (1.0f - 0.99999f) * emission * 0.5;
  const double selected = stay * emission * emission;
  const double expected =
      (selected + mixed) / (selected + 2 * mixed + stay * 0.25);
  const auto probabilities = patch_match.GetSelProbMap();
  ASSERT_EQ(probabilities.GetData().size(), 4);
  for (const float value : probabilities.GetData()) {
    EXPECT_NEAR(value, expected, 2e-5);
  }
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

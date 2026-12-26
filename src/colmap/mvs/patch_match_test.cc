// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match.h"

#include "colmap/util/cuda.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(PatchMatch, SourceDepthLeasesPreserveGeometry) {
  std::vector<Image> images;
  std::vector<DepthMap> depths;
  std::vector<NormalMap> normals(3);
  const float K[9] = {40, 0, 8, 0, 40, 4, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int view = 0; view < 3; ++view) {
    const int width = 17 + 2 * view;
    const int height = 9 + view;
    const float T[3] = {-0.05f * view, 0, 0};
    images.emplace_back("", width, height, K, R, T);
    Bitmap bitmap(width, height, false);
    depths.emplace_back(width, height, 1, 3);
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        bitmap.SetPixel(
            x, y, BitmapColor<uint8_t>(((x + view) * 37 + y * 53) % 251));
        depths.back().Set(
            y, x, 2.0f + 0.003f * view + 0.0004f * x + 0.0005f * y);
      }
    }
    images.back().SetBitmap(std::move(bitmap));
  }
  normals[0] = NormalMap(17, 9);
  normals[0].Fill(0);
  for (int y = 0; y < 9; ++y) {
    for (int x = 0; x < 17; ++x) {
      normals[0].Set(y, x, 2, -1.0f);
    }
  }

  PatchMatchOptions options;
  options.geom_consistency = true;
  options.gpu_index = "0";
  options.depth_min = 1;
  options.depth_max = 3;
  options.window_radius = 1;
  options.sigma_spatial = 1;
  options.num_samples = 3;
  options.num_iterations = 2;
  options.filter_min_ncc = -1;
  options.filter_min_triangulation_angle = 0;
  options.filter_min_num_consistent = 2;

  const PatchMatch::Problem copied{0, {1, 2}, &images, &depths, &normals};
  std::vector<DepthMap> mixed_depths(3);
  mixed_depths[0] = depths[0];
  mixed_depths[2] = depths[2];
  std::vector<std::shared_ptr<const DepthMap>> leases(3);
  leases[1] = std::make_shared<DepthMap>(depths[0]);
  const PatchMatch::Problem mixed{
      0, {1, 2}, &images, &mixed_depths, &normals, &leases};
  EXPECT_THROW(PatchMatch(options, mixed).Check(), std::invalid_argument);
  leases[1] = std::make_shared<DepthMap>(depths[1]);
  // A non-owning lease must fall back to the independent source copy.
  leases[2] = {std::shared_ptr<const void>{}, &depths[0]};
  EXPECT_EQ(&mixed.InputDepthMap(2), &mixed_depths[2]);
  ASSERT_NO_THROW(PatchMatch(options, mixed).Check());

  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP() << "No CUDA/HIP device available";
  }

  PatchMatch expected(options, copied);
  PatchMatch actual(options, mixed);
  expected.Run();
  actual.Run();
  const auto expected_depth = expected.GetDepthMap();
  const auto actual_depth = actual.GetDepthMap();
  ASSERT_TRUE(std::any_of(expected_depth.GetData().begin(),
                          expected_depth.GetData().end(),
                          [](float depth) { return depth > 0.0f; }));
  EXPECT_EQ(actual_depth.GetData(), expected_depth.GetData());
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

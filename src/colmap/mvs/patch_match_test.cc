// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match.h"

#include "colmap/mvs/consistency_graph.h"
#include "colmap/util/cuda.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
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
  options.filter_min_num_consistent = 1;
  options.write_consistency_graph = true;

  const PatchMatch::Problem copied{0, {1, 2}, &images, &depths, &normals};
  std::vector<DepthMap> reference_only(3);
  reference_only[0] = depths[0];
  std::vector<std::shared_ptr<const DepthMap>> leases(3);
  leases[1] = std::make_shared<DepthMap>(depths[0]);
  leases[2] = std::make_shared<DepthMap>(depths[2]);
  const PatchMatch::Problem shared{
      0, {1, 2}, &images, &reference_only, &normals, &leases};
  EXPECT_THROW(PatchMatch(options, shared).Check(), std::invalid_argument);
  leases[1] = std::make_shared<DepthMap>(depths[1]);
  ASSERT_NO_THROW(PatchMatch(options, shared).Check());

  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP() << "No CUDA/HIP device available";
  }

  PatchMatch expected(options, copied);
  PatchMatch actual(options, shared);
  expected.Run();
  actual.Run();
  const auto expect_exact = [](const Mat<float>& a, const Mat<float>& b) {
    ASSERT_GT(a.GetNumBytes(), 0);
    ASSERT_EQ(a.GetNumBytes(), b.GetNumBytes());
    EXPECT_EQ(std::memcmp(a.GetPtr(), b.GetPtr(), a.GetNumBytes()), 0);
  };
  expect_exact(expected.GetDepthMap(), actual.GetDepthMap());
  expect_exact(expected.GetNormalMap(), actual.GetNormalMap());
  const auto expected_graph = expected.GetConsistencyGraph();
  const auto actual_graph = actual.GetConsistencyGraph();
  int observations = 0;
  for (int y = 0; y < 9; ++y) {
    for (int x = 0; x < 17; ++x) {
      int expected_count = 0;
      int actual_count = 0;
      const int* expected_ids = nullptr;
      const int* actual_ids = nullptr;
      expected_graph.GetImageIdxs(y, x, &expected_count, &expected_ids);
      actual_graph.GetImageIdxs(y, x, &actual_count, &actual_ids);
      ASSERT_EQ(expected_count, actual_count);
      if (expected_count > 0) {
        observations += expected_count;
        EXPECT_TRUE(std::equal(
            expected_ids, expected_ids + expected_count, actual_ids));
      }
    }
  }
  EXPECT_GT(observations, 0);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

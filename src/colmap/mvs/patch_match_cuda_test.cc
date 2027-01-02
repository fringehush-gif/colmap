// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match_cuda.h"

#include "colmap/util/cuda.h"

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(PatchMatchCuda, OverlappingProbabilityHistory) {
  if (GetNumCudaDevices() == 0) {
    GTEST_SKIP() << "No CUDA device available";
  }
  constexpr size_t kWidth = 321;
  constexpr size_t kHeight = 289;
  PatchMatchOptions options;
  options.gpu_index = "0";
  options.depth_min = 1;
  options.depth_max = 5;
  options.sigma_spatial = 5;
  options.num_iterations = 1;
  options.num_samples = 3;
  options.geom_consistency = false;
  options.filter = false;

  std::vector<Image> images;
  for (int i = 0; i < 3; ++i) {
    const float K[] = {120, 0, 160, 0, 120, 144, 0, 0, 1};
    const float R[] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float T[] = {-0.05f * i, 0, 0};
    images.emplace_back("unused", kWidth, kHeight, K, R, T);
    Bitmap bitmap(kWidth, kHeight, false);
    for (size_t y = 0; y < kHeight; ++y) {
      for (size_t x = 0; x < kWidth; ++x) {
        const size_t u = x + 2 * i;
        bitmap.RowMajorData()[y * kWidth + x] = (u * 13 + y * 7 + u * y) % 256;
      }
    }
    images.back().SetBitmap(std::move(bitmap));
  }
  PatchMatch::Problem problem;
  problem.ref_image_idx = 0;
  problem.src_image_idxs = {1, 2};
  problem.images = &images;

  // A default solver must leave the mapping slot available.
  ASSERT_FALSE(options.use_mapped_probability_history);
  PatchMatchCuda device(options, problem);
  device.Run();

  options.use_mapped_probability_history = true;
  problem.src_image_idxs = {2, 1};

  // Keep the first history alive while the second solver runs. On a
  // mapping-capable device the second must fall back to device storage.
  auto first = std::make_unique<PatchMatchCuda>(options, problem);
  first->Run();
  const auto probabilities = first->GetSelProbMap();
  ASSERT_EQ(probabilities.GetWidth(), kWidth);
  ASSERT_EQ(probabilities.GetHeight(), kHeight);
  ASSERT_EQ(probabilities.GetDepth(), 2u);

  // A different source order must not overwrite the first solver's history.
  problem.src_image_idxs = {1, 2};
  PatchMatchCuda second(options, problem);
  second.Run();
  EXPECT_EQ(device.GetSelProbMap().GetData(), second.GetSelProbMap().GetData());
  EXPECT_NE(probabilities.GetData(), second.GetSelProbMap().GetData());
  EXPECT_EQ(probabilities.GetData(), first->GetSelProbMap().GetData());

  first.reset();
  PatchMatchCuda third(options, problem);
  third.Run();
  EXPECT_EQ(second.GetSelProbMap().GetData(), third.GetSelProbMap().GetData());
  EXPECT_EQ(second.GetDepthMap().GetData(), third.GetDepthMap().GetData());
  EXPECT_EQ(second.GetNormalMap().GetData(), third.GetNormalMap().GetData());
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

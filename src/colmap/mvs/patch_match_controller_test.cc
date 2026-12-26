// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/patch_match.h"
#include "colmap/mvs/consistency_graph.h"
#include "colmap/mvs/workspace.h"

#include <stdexcept>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace mvs {

TEST(PatchMatch, FailedRunWithholdsResults) {
  PatchMatchOptions options;
  options.probability_unorm16 = true;
  options.geom_consistency = false;
  PatchMatch match(options, PatchMatch::Problem{});
  EXPECT_THROW(match.Run(), std::invalid_argument);
  EXPECT_THROW(match.GetDepthMap(), std::invalid_argument);
  EXPECT_THROW(match.GetNormalMap(), std::invalid_argument);
  EXPECT_THROW(match.GetSelProbMap(), std::invalid_argument);
  EXPECT_THROW(match.GetConsistencyGraph(), std::invalid_argument);
}

TEST(PatchMatchController, AcceptsInferredDepthForCompactProbabilities) {
  PatchMatchOptions options;
  options.probability_unorm16 = true;
  options.depth_min = 0.1;
  PatchMatchController controller(options, {}, "unsupported", "");
  // Reaching workspace validation means depth inference was admitted.
  EXPECT_THAT([&] { controller.Run(); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("Invalid input format")));
}

}  // namespace mvs
}  // namespace colmap

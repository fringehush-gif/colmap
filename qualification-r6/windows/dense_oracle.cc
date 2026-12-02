// SPDX-License-Identifier: BSD-3-Clause

// Qualification-only larger public-API replay of the maintained full-scan
// oracle.
#include "thirdparty/VLFeat/covdet.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

int main() {
  try {
    constexpr int size = 1024;
    std::vector<float> image(size * size);
    uint32_t state = 1;
    for (float &pixel : image) {
      state = 1664525u * state + 1013904223u;
      pixel = static_cast<float>(state >> 24u) / 255.0f;
    }
    const std::unique_ptr<VlCovDet, decltype(&vl_covdet_delete)> detector(
        vl_covdet_new(VL_COVDET_METHOD_DOG), &vl_covdet_delete);
    if (!detector ||
        vl_covdet_put_image(detector.get(), image.data(), size, size)) {
      throw std::runtime_error("Detector initialization failed");
    }
    vl_covdet_set_non_extrema_suppression_threshold(detector.get(), 0.0);
    vl_covdet_detect(detector.get(), 32768);
    const auto count = vl_covdet_get_num_features(detector.get());
    if (count < 1000)
      throw std::runtime_error("Dense witness is not dense");
    const auto *features = vl_covdet_get_features(detector.get());
    const std::vector<VlCovDetFeature> unsuppressed(features, features + count);
    size_t total = 0;
    for (const double tolerance : {0.5, 1.0, 2.0}) {
      auto expected = unsuppressed;
      size_t suppressed = 0;
      for (size_t i = 0; i < expected.size(); ++i) {
        const double x = expected[i].frame.x;
        const double y = expected[i].frame.y;
        const double sigma = expected[i].frame.a11;
        const double score = expected[i].peakScore;
        if (score == 0)
          continue;
        for (auto &candidate : expected) {
          const double dx = candidate.frame.x - x;
          const double dy = candidate.frame.y - y;
          const double candidate_sigma = candidate.frame.a11;
          const double candidate_score = candidate.peakScore;
          if (candidate_score == 0)
            continue;
          if (sigma < (1 + tolerance) * candidate_sigma &&
              candidate_sigma < (1 + tolerance) * sigma &&
              std::abs(dx) < tolerance * sigma &&
              std::abs(dy) < tolerance * sigma &&
              std::abs(score) > std::abs(candidate_score)) {
            candidate.peakScore = 0;
            ++suppressed;
          }
        }
      }
      expected.erase(
          std::remove_if(expected.begin(), expected.end(),
                         [](const auto &f) { return f.peakScore == 0; }),
          expected.end());
      vl_covdet_set_non_extrema_suppression_threshold(detector.get(),
                                                      tolerance);
      vl_covdet_detect(detector.get(), 32768);
      if (vl_covdet_get_num_features(detector.get()) != expected.size() ||
          vl_covdet_get_num_non_extrema_suppressed(detector.get()) !=
              suppressed ||
          std::memcmp(vl_covdet_get_features(detector.get()), expected.data(),
                      expected.size() * sizeof(VlCovDetFeature)) != 0) {
        throw std::runtime_error("Full-scan state/output mismatch");
      }
      total += suppressed;
      std::cout << "{\"unsuppressed\":" << count
                << ",\"tolerance\":" << tolerance
                << ",\"retained\":" << expected.size()
                << ",\"suppressed\":" << suppressed << "}\n";
    }
    if (total == 0)
      throw std::runtime_error("No suppression exercised");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

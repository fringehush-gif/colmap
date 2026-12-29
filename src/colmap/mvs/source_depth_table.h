// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace colmap {
namespace mvs {
namespace internal {

constexpr size_t kDepthTableSize = 65536;

// Encode one source map. Zero is also the texture border. Preserve sparse
// prefixes and all non-positive or non-normal values as float bit patterns.
inline bool EncodeSourceDepth(const std::vector<float>& depths,
                              std::vector<uint16_t>* codes,
                              float* table) {
  constexpr uint32_t kMinLevels = 32;
  struct Bin {
    uint32_t count = 0;
    uint32_t levels = 0;
    uint32_t start = 0;
  };
  if (depths.size() > UINT32_MAX) {
    return false;
  }
  std::vector<Bin> bins(0x7f80);
  const auto bits = [](const float& value) {
    uint32_t word;
    std::memcpy(&word, &value, sizeof(word));
    return word;
  };
  uint64_t required = 1;
  for (const float& depth : depths) {
    const uint32_t word = bits(depth);
    if (word >= 0x00800000u && word < 0x7f800000u) {
      ++bins[word >> 16].count;
    } else if (word != 0) {
      ++required;
    }
  }

  // With at least 32 levels per high word the midpoint error is at
  // most 1024 float steps. Spend spare entries on frequent ranges.
  double weight = 0;
  for (const auto& bin : bins) {
    required += std::min(kMinLevels, bin.count);
    if (bin.count > kMinLevels) {
      weight += std::cbrt(static_cast<double>(bin.count));
    }
  }
  if (required > kDepthTableSize) {
    return false;
  }

  const uint32_t spare = kDepthTableSize - required;
  uint32_t remaining = spare;
  uint32_t next = 1;
  table[0] = 0;
  for (uint32_t h = 0; h < bins.size(); ++h) {
    auto& bin = bins[h];
    if (bin.count <= kMinLevels) {
      continue;
    }
    // Cube-root weighting minimizes sum(count / levels^2) at fixed size.
    const uint32_t extra = std::min(
        remaining,
        static_cast<uint32_t>(spare * std::cbrt(static_cast<double>(bin.count)) /
                              weight));
    remaining -= extra;
    if (bin.count <= kMinLevels + extra) {
      continue;
    }
    bin.levels = kMinLevels + extra;
    bin.start = next;
    for (uint32_t j = 0; j < bin.levels; ++j) {
      const uint32_t word =
          (h << 16) + ((2 * j + 1) * 32768u) / bin.levels;
      std::memcpy(&table[next++], &word, sizeof(word));
    }
  }

  codes->resize(depths.size());
  for (size_t i = 0; i < depths.size(); ++i) {
    const uint32_t word = bits(depths[i]);
    const uint32_t h = word >> 16;
    if (word == 0) {
      (*codes)[i] = 0;
    } else if (h < bins.size() && bins[h].levels != 0) {
      const auto& bin = bins[h];
      (*codes)[i] = static_cast<uint16_t>(
          bin.start + (((word & 65535u) * bin.levels) >> 16));
    } else {
      (*codes)[i] = static_cast<uint16_t>(next);
      std::memcpy(&table[next++], &word, sizeof(word));
    }
  }
  return true;
}

}  // namespace internal
}  // namespace mvs
}  // namespace colmap

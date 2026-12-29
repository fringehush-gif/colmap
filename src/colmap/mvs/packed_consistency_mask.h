// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/mvs/gpu_mat.h"
#include "colmap/util/logging.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace colmap {
namespace mvs {

inline size_t PackedConsistencyMaskDepth(const size_t num_sources) {
  return (num_sources + 7) / 8;
}

__host__ __device__ inline uint8_t PackedConsistencyMaskBit(
    const size_t source) {
  return static_cast<uint8_t>(1u << (source % 8));
}

// Each column owner writes its source flags serially, so updating a byte does
// not require an atomic operation. Source-parallel writers must not use this
// view.
struct PackedConsistencyMaskView {
  GpuMatView<uint8_t> bytes;

  __device__ void Set(const size_t row,
                      const size_t col,
                      const size_t source,
                      const uint8_t value) {
    const size_t plane = source / 8;
    const uint8_t bit = PackedConsistencyMaskBit(source);
    const uint8_t packed = bytes.Get(row, col, plane);
    bytes.Set(row,
              col,
              plane,
              value ? static_cast<uint8_t>(packed | bit)
                    : static_cast<uint8_t>(packed & ~bit));
  }
};

inline std::vector<int> DecodePackedConsistencyMask(
    const Mat<uint8_t>& mask, const std::vector<int>& source_image_idxs) {
  const size_t num_pixels = mask.GetWidth() * mask.GetHeight();
  if (num_pixels == 0 || source_image_idxs.empty()) {
    return {};
  }
  // Count flags in contiguous planes before allocating the output records.
  const auto& data = mask.GetData();
  THROW_CHECK_GE(data.size() / num_pixels,
                 PackedConsistencyMaskDepth(source_image_idxs.size()));
  std::vector<uint8_t> occupied(num_pixels, 0);
  size_t num_ids = 0;
  for (size_t d = 0; d < source_image_idxs.size(); ++d) {
    const auto* plane = data.data() + (d / 8) * num_pixels;
    for (size_t i = 0; i < num_pixels; ++i) {
      const bool valid = (plane[i] & PackedConsistencyMaskBit(d)) != 0;
      occupied[i] |= valid;
      num_ids += valid;
    }
  }
  std::vector<int> result;
  result.reserve(num_ids + 3 * std::count(occupied.begin(), occupied.end(), 1));
  std::vector<int> record(3 + source_image_idxs.size());
  for (size_t r = 0; r < mask.GetHeight(); ++r) {
    for (size_t c = 0; c < mask.GetWidth(); ++c) {
      if (!occupied[r * mask.GetWidth() + c]) {
        continue;
      }
      size_t count = 0;
      for (size_t d = 0; d < source_image_idxs.size(); ++d) {
        // Rejected sources leave the next slot available for reuse.
        record[3 + count] = source_image_idxs[d];
        count += (mask.Get(r, c, d / 8) & PackedConsistencyMaskBit(d)) != 0;
      }
      record[0] = c;
      record[1] = r;
      record[2] = count;
      result.insert(result.end(), record.begin(), record.begin() + 3 + count);
    }
  }
  return result;
}

}  // namespace mvs
}  // namespace colmap

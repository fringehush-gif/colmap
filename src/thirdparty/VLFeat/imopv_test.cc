// SPDX-License-Identifier: BSD-3-Clause

#include "thirdparty/VLFeat/imopv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

namespace {

class VLFeatConvolution : public testing::Test {
 protected:
  void SetUp() override { simd_enabled_ = vl_get_simd_enabled(); }
  void TearDown() override { vl_set_simd_enabled(simd_enabled_); }

 private:
  vl_bool simd_enabled_;
};

template <typename T>
constexpr auto Convolution() {
  if constexpr (std::is_same_v<T, float>) {
    return vl_imconvcol_vf;
  } else {
    return vl_imconvcol_vd;
  }
}

// Match the documented convolution and descending tap order.
template <typename T>
void ReferenceConvolve(T* dst,
                       int dst_stride,
                       const T* src,
                       int width,
                       int height,
                       int src_stride,
                       const T* filter,
                       int begin,
                       int end,
                       int step,
                       unsigned int flags,
                       bool reverse_taps = false) {
  for (int x = 0; x < width; ++x) {
    for (int y = 0, output_y = 0; y < height; y += step, ++output_y) {
      T sum = 0;
      for (int i = 0; i <= end - begin; ++i) {
        const int tap = reverse_taps ? begin + i : end - i;
        const int row = y - tap;
        const bool outside = row < 0 || row >= height;
        const T value =
            outside && (flags & VL_PAD_MASK) == VL_PAD_BY_ZERO
                ? T(0)
                : src[std::clamp(row, 0, height - 1) * src_stride + x];
        sum += value * filter[tap - begin];
      }
      dst[(flags & VL_TRANSPOSE) ? x * dst_stride + output_y
                                 : output_y * dst_stride + x] = sum;
    }
  }
}

template <typename T>
void CheckSupportsAndLayouts() {
  struct Layout {
    int width, height, step, padding;
    bool transpose;
  };
  const Layout layouts[] = {{13, 5, 1, 3, false},
                            {13, 5, 3, 3, true},
                            {5, 5, 2, 0, true},
                            {127, 33, 1, 1, false},
                            {128, 31, 1, 0, false},
                            {128, 32, 1, 0, false},
                            {129, 33, 3, 15, true},
                            {129, 33, 1, 16, false}};
  alignas(16) std::array<T, 33 * 145> source;
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = T(int(i % 29) - 14) * T(0.125);
  }
  const auto original = source;
  const T filter[] = {T(0.125), T(0.5), T(0.375)};
  for (const int simd : {0, 1}) {
    vl_set_simd_enabled(simd);
    SCOPED_TRACE(simd);
    for (const auto& layout : layouts) {
      const auto [width, height, step, padding, transpose] = layout;
      SCOPED_TRACE(testing::Message()
                   << width << "x" << height << " step=" << step
                   << " padding=" << padding << " transpose=" << transpose);
      const int src_stride = width + padding;
      const int output_height = (height - 1) / step + 1;
      const int dst_stride = (transpose ? output_height : width) + padding;
      const int output_size = transpose
                                  ? (width - 1) * dst_stride + output_height
                                  : (output_height - 1) * dst_stride + width;
      for (const unsigned int mode : {VL_PAD_BY_ZERO, VL_PAD_BY_CONTINUITY}) {
        SCOPED_TRACE(mode);
        const unsigned int flags = mode | (transpose ? VL_TRANSPOSE : 0);
        // Include untouched row padding and a suffix guard in exact equality.
        std::vector<T> expected(output_size + 16, T(-999));
        auto actual = expected;
        ReferenceConvolve(expected.data(),
                          dst_stride,
                          source.data(),
                          width,
                          height,
                          src_stride,
                          filter,
                          -1,
                          1,
                          step,
                          flags);
        Convolution<T>()(actual.data(),
                         dst_stride,
                         source.data(),
                         width,
                         height,
                         src_stride,
                         filter,
                         -1,
                         1,
                         step,
                         flags);
        ASSERT_EQ(
            std::memcmp(
                actual.data(), expected.data(), actual.size() * sizeof(T)),
            0);
        ASSERT_EQ(source, original);
      }
    }
  }
}

TEST_F(VLFeatConvolution, FloatSupportsAndLayouts) {
  CheckSupportsAndLayouts<float>();
}
TEST_F(VLFeatConvolution, DoubleSupportsAndLayouts) {
  CheckSupportsAndLayouts<double>();
}

template <typename T, int width = 9, int height = 3>
void CheckWhollyOutsidePadding(int dispatch = 1) {
  constexpr int src_stride = (width + 15) / 16 * 16;
  alignas(16) std::array<T, height * src_stride> source{};
  for (int x = 0; x < width; ++x) {
    source[x] = T(-3);
    source[(height - 1) * src_stride + x] = T(x + 1);
  }
  const T filter[] = {T(0.25), T(0.75)};
  for (const int simd : {dispatch}) {
    vl_set_simd_enabled(simd);
    for (const vl_index begin : {vl_index(-height - 1), vl_index(height + 1)}) {
      for (const unsigned int mode : {VL_PAD_BY_ZERO, VL_PAD_BY_CONTINUITY}) {
        SCOPED_TRACE(testing::Message()
                     << "element bytes=" << sizeof(T) << " simd=" << simd
                     << " begin=" << begin << " padding=" << mode);
        std::vector<T> actual(width * height, T(-999));
        Convolution<T>()(actual.data(),
                         width,
                         source.data(),
                         width,
                         height,
                         src_stride,
                         filter,
                         begin,
                         begin + 1,
                         1,
                         mode);
        // All taps are outside. Their unit sum reproduces the edge row,
        // without subtracting extreme indices in the reference itself.
        for (int y = 0; y < height; ++y) {
          for (int x = 0; x < width; ++x) {
            const T expected =
                mode == VL_PAD_BY_ZERO
                    ? T(0)
                    : source[(begin < 0 ? (height - 1) * src_stride : 0) + x];
            EXPECT_EQ(actual[y * width + x], expected);
          }
        }
      }
    }
  }
}

TEST_F(VLFeatConvolution, Sse2WhollyOutsidePaddingUsesEdgeRows) {
#ifdef VL_DISABLE_SSE2
  GTEST_SKIP() << "SSE2 convolution is disabled";
#else
  if (!vl_cpu_has_sse2()) GTEST_SKIP() << "SSE2 is unavailable";
  CheckWhollyOutsidePadding<float, 129, 33>();
  CheckWhollyOutsidePadding<double>();
#endif
}

TEST_F(VLFeatConvolution, GenericWhollyOutsidePaddingUsesEdgeRows) {
  CheckWhollyOutsidePadding<float>(0);
  CheckWhollyOutsidePadding<double>(0);
}

TEST_F(VLFeatConvolution, ShiftedOverlapKeepsColumnOrder) {
  constexpr int width = 160, height = 33, offset = 4;
  alignas(16) std::array<float, width * height + offset> actual;
  for (size_t i = 0; i < actual.size(); ++i) {
    actual[i] = float(i % 19) / 8;
  }
  auto expected = actual;
  const float filter[] = {0.125f, 0.25f, 0.125f};
  const auto convolve = [&](float* buffer) {
    Convolution<float>()(buffer + offset,
                         width,
                         buffer,
                         width,
                         height,
                         width,
                         filter,
                         -1,
                         1,
                         1,
                         VL_PAD_BY_CONTINUITY);
  };
  // The destination starts one vector into the source. Conventional column
  // order must be retained for this overlapping layout.
  vl_set_simd_enabled(0);
  convolve(expected.data());
  vl_set_simd_enabled(1);
  convolve(actual.data());
  EXPECT_EQ(actual, expected);
}

template <typename T>
void CheckRounding() {
  constexpr int width = std::is_same_v<T, float> ? 128 : 13;
  constexpr int height = 33, src_stride = (width + 15) / 16 * 16;
  alignas(16) std::array<T, height * src_stride> input;
  for (size_t i = 0; i < input.size(); ++i) {
    // Exact products isolate summation order from multiply-add contraction.
    input[i] = std::ldexp((i % 3 == 0) ? T(1) : T(-1),
                          6 * static_cast<int>(i % 7) - 18);
  }
  const T filter[] = {T(0.1), T(-0.7), T(1.3), T(0.9), T(-0.1)};
  std::array<T, width * height> actual, expected, reversed;
  const auto reference = [&](auto& pixels, bool reverse_taps) {
    ReferenceConvolve(pixels.data(),
                      width,
                      input.data(),
                      width,
                      height,
                      src_stride,
                      filter,
                      -2,
                      2,
                      1,
                      VL_PAD_BY_CONTINUITY,
                      reverse_taps);
  };
  reference(expected, false);
  reference(reversed, true);
  ASSERT_NE(expected, reversed);
  for (const int simd : {0, 1}) {
    vl_set_simd_enabled(simd);
    Convolution<T>()(actual.data(),
                     width,
                     input.data(),
                     width,
                     height,
                     src_stride,
                     filter,
                     -2,
                     2,
                     1,
                     VL_PAD_BY_CONTINUITY);
    // Compare bits deliberately to preserve floating-point tap order.
    // NOLINTNEXTLINE(bugprone-suspicious-memory-comparison)
    EXPECT_EQ(std::memcmp(actual.data(), expected.data(), sizeof(actual)), 0)
        << "element bytes=" << sizeof(T) << " simd=" << simd;
  }
}

TEST_F(VLFeatConvolution, NonDyadicCancellationRetainsTapOrderBits) {
  CheckRounding<float>();
  CheckRounding<double>();
}

}  // namespace

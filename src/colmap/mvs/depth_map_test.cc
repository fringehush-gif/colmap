// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/depth_map.h"
#include "colmap/mvs/source_depth_table.h"

#include "colmap/util/testing.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(DepthMap, SourceDepthTable) {
  std::vector<float> depths(100000);
  for (size_t i = 0; i < depths.size(); ++i) {
    depths[i] = 1.0f + static_cast<float>(i % 65536) / 8388608.0f;
  }
  std::vector<uint16_t> codes;
  std::vector<float> table(internal::kDepthTableSize);
  ASSERT_TRUE(internal::EncodeSourceDepth(depths, &codes, table.data()));
  ASSERT_EQ(codes.size(), depths.size());
  for (size_t i = 0; i < depths.size(); ++i) {
    EXPECT_NEAR(table[codes[i]], depths[i], depths[i] / 8192);
  }
}

TEST(DepthMap, SourceDepthTableLiteralsAndOverflow) {
  std::vector<float> depths(internal::kDepthTableSize, -1.0f);
  depths[0] = 0;
  depths[1] = -0.0f;
  depths[2] = std::numeric_limits<float>::denorm_min();
  depths[3] = std::numeric_limits<float>::infinity();
  depths[4] = std::numeric_limits<float>::quiet_NaN();
  std::vector<uint16_t> codes;
  std::vector<float> table(internal::kDepthTableSize);
  ASSERT_TRUE(internal::EncodeSourceDepth(depths, &codes, table.data()));
  ASSERT_EQ(codes.size(), depths.size());
  EXPECT_EQ(codes.front(), 0);
  EXPECT_EQ(codes.back(), 65535);
  for (size_t i = 0; i < depths.size(); ++i) {
    EXPECT_EQ(std::memcmp(&depths[i], &table[codes[i]], sizeof(float)), 0);
  }
  depths.front() = -1;
  EXPECT_FALSE(internal::EncodeSourceDepth(depths, &codes, table.data()));
}

TEST(DepthMap, Empty) {
  DepthMap depth_map;
  EXPECT_EQ(depth_map.GetWidth(), 0);
  EXPECT_EQ(depth_map.GetHeight(), 0);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), -1);
  EXPECT_EQ(depth_map.GetDepthMax(), -1);
}

TEST(DepthMap, NonEmpty) {
  DepthMap depth_map(1, 2, 0, 1);
  EXPECT_EQ(depth_map.GetWidth(), 1);
  EXPECT_EQ(depth_map.GetHeight(), 2);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), 0);
  EXPECT_EQ(depth_map.GetDepthMax(), 1);
}

TEST(DepthMap, ReadRequiresOneChannel) {
  const auto path = CreateTestDir() / "depth.bin";
  DepthMap map(1, 2, 0.25f, 100.0f);
  map.Fill(7.0f);

  Mat<float>(3, 1, 3).Write(path);
  Mat<float>& reader = map;
  EXPECT_THROW(reader.Read(path), std::invalid_argument);
  EXPECT_EQ(map.GetWidth(), 1);
  EXPECT_EQ(map.GetHeight(), 2);
  EXPECT_EQ(map.GetData(), std::vector<float>({7.0f, 7.0f}));

  DepthMap(3, 1, 0.0f, 1.0f).Write(path);
  reader.Read(path);
  EXPECT_EQ(map.GetWidth(), 3);
  EXPECT_EQ(map.GetHeight(), 1);
  EXPECT_EQ(map.GetDepth(), 1);
}

TEST(DepthMap, Rescale) {
  DepthMap depth_map(6, 7, 0, 1);
  depth_map.Rescale(0.5);
  EXPECT_EQ(depth_map.GetWidth(), 3);
  EXPECT_EQ(depth_map.GetHeight(), 4);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), 0);
  EXPECT_EQ(depth_map.GetDepthMax(), 1);
}

TEST(DepthMap, Downsize) {
  DepthMap depth_map(6, 7, 0, 1);
  depth_map.Downsize(2, 4);
  EXPECT_EQ(depth_map.GetWidth(), 2);
  EXPECT_EQ(depth_map.GetHeight(), 2);
  EXPECT_EQ(depth_map.GetDepth(), 1);
  EXPECT_EQ(depth_map.GetDepthMin(), 0);
  EXPECT_EQ(depth_map.GetDepthMax(), 1);
}

TEST(DepthMap, ToBitmap) {
  DepthMap depth_map(2, 2, 0.1, 0.9);
  depth_map.Fill(0.9);
  depth_map.Set(0, 0, 0, 0.1);
  depth_map.Set(0, 1, 0, 0.5);
  const Bitmap bitmap = depth_map.ToBitmap(0, 100);
  EXPECT_EQ(bitmap.Width(), depth_map.GetWidth());
  EXPECT_EQ(bitmap.Height(), depth_map.GetHeight());
  EXPECT_TRUE(bitmap.IsRGB());
  EXPECT_EQ(bitmap.GetPixel(0, 0).value(), BitmapColor<uint8_t>(0, 0, 128));
  EXPECT_EQ(bitmap.GetPixel(0, 1).value(), BitmapColor<uint8_t>(128, 0, 0));
  EXPECT_EQ(bitmap.GetPixel(1, 0).value(), BitmapColor<uint8_t>(128, 255, 127));
  EXPECT_EQ(bitmap.GetPixel(1, 1).value(), BitmapColor<uint8_t>(128, 0, 0));
}

TEST(DepthMap, ToBitmapConstantDepth) {
  DepthMap depth_map(2, 2, 0, 2);
  depth_map.Fill(1);
  depth_map.Set(0, 0, 0, 0);
  const Bitmap bitmap = depth_map.ToBitmap(0, 100);
  EXPECT_EQ(bitmap.GetPixel(0, 0).value(), BitmapColor<uint8_t>(0));
  const BitmapColor<uint8_t> valid_color = JetColormap::ToBitmapColor(0.5f);
  EXPECT_EQ(bitmap.GetPixel(1, 0).value(), valid_color);
  EXPECT_EQ(bitmap.GetPixel(0, 1).value(), valid_color);
  EXPECT_EQ(bitmap.GetPixel(1, 1).value(), valid_color);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

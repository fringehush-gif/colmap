// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/mat.h"

#include "colmap/util/endian.h"
#include "colmap/util/testing.h"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

TEST(Mat, Empty) {
  Mat<int> mat;
  EXPECT_EQ(mat.GetWidth(), 0);
  EXPECT_EQ(mat.GetHeight(), 0);
  EXPECT_EQ(mat.GetDepth(), 0);
  EXPECT_EQ(mat.GetNumBytes(), 0);
}

TEST(Mat, NonEmpty) {
  Mat<int> mat(1, 2, 3);
  EXPECT_EQ(mat.GetWidth(), 1);
  EXPECT_EQ(mat.GetHeight(), 2);
  EXPECT_EQ(mat.GetDepth(), 3);
  EXPECT_EQ(mat.GetNumBytes(), 24);
}

TEST(Mat, GetSet) {
  Mat<int> mat(1, 2, 3);

  EXPECT_EQ(mat.GetNumBytes(), 24);

  mat.Set(0, 0, 0, 1);
  mat.Set(0, 0, 1, 2);
  mat.Set(0, 0, 2, 3);
  mat.Set(1, 0, 0, 4);
  mat.Set(1, 0, 1, 5);
  mat.Set(1, 0, 2, 6);

  EXPECT_EQ(mat.Get(0, 0, 0), 1);
  EXPECT_EQ(mat.Get(0, 0, 1), 2);
  EXPECT_EQ(mat.Get(0, 0, 2), 3);
  EXPECT_EQ(mat.Get(1, 0, 0), 4);
  EXPECT_EQ(mat.Get(1, 0, 1), 5);
  EXPECT_EQ(mat.Get(1, 0, 2), 6);

  int slice[3];
  mat.GetSlice(0, 0, slice);
  EXPECT_EQ(slice[0], 1);
  EXPECT_EQ(slice[1], 2);
  EXPECT_EQ(slice[2], 3);
  mat.GetSlice(1, 0, slice);
  EXPECT_EQ(slice[0], 4);
  EXPECT_EQ(slice[1], 5);
  EXPECT_EQ(slice[2], 6);
}

TEST(Mat, ReadWrite) {
  const auto path = CreateTestDir() / "mat.bin";
  Mat<float> original(2, 3, 3);
  for (size_t i = 0; i < original.GetData().size(); ++i) {
    original.GetPtr()[i] = static_cast<float>(i) / 2 - 3;
  }
  original.Write(path);

  Mat<float> loaded;
  loaded.Read(path);
  EXPECT_EQ(loaded.GetWidth(), original.GetWidth());
  EXPECT_EQ(loaded.GetHeight(), original.GetHeight());
  EXPECT_EQ(loaded.GetDepth(), original.GetDepth());
  EXPECT_EQ(loaded.GetData(), original.GetData());
}

TEST(Mat, ReadValidationPreservesExistingMap) {
  const auto path = CreateTestDir() / "mat.bin";
  const std::string max = std::to_string(std::numeric_limits<size_t>::max());
  const std::vector<std::string> headers = {"1x1&1&",
                                            "1&",
                                            "1&0&1&",
                                            "1&1&-" + max + "&",
                                            max + "0&1&1&",
                                            max + "&" + max + "&1&",
                                            "2&1&1&"};
  Mat<float> previous(3, 1, 1);
  previous.Fill(-2.5f);

  for (const auto& header : headers) {
    SCOPED_TRACE(header);
    std::ofstream file(path, std::ios::binary);
    file << header;
    WriteBinaryLittleEndian<float>(&file, 1.5f);
    file.close();
    ASSERT_TRUE(file);

    Mat<float> loaded = previous;
    EXPECT_THROW(loaded.Read(path), std::invalid_argument);
    EXPECT_EQ(loaded.GetWidth(), previous.GetWidth());
    EXPECT_EQ(loaded.GetHeight(), previous.GetHeight());
    EXPECT_EQ(loaded.GetDepth(), previous.GetDepth());
    EXPECT_EQ(loaded.GetData(), previous.GetData());
  }
}

TEST(Mat, Fill) {
  Mat<int> mat(1, 2, 3);

  EXPECT_EQ(mat.GetNumBytes(), 24);

  mat.Fill(10);
  mat.Set(0, 0, 0, 10);
  mat.Set(0, 0, 1, 10);
  mat.Set(0, 0, 2, 10);
  mat.Set(1, 0, 0, 10);
  mat.Set(1, 0, 1, 10);
  mat.Set(1, 0, 2, 10);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

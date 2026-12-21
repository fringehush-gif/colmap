// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/feature/utils.h"

#include "colmap/math/math.h"
#include "colmap/sensor/bitmap.h"

#include <algorithm>

namespace colmap {

std::vector<Eigen::Vector2d> FeatureKeypointsToPointsVector(
    const FeatureKeypoints& keypoints) {
  std::vector<Eigen::Vector2d> points(keypoints.size());
  for (size_t i = 0; i < keypoints.size(); ++i) {
    points[i] = Eigen::Vector2d(keypoints[i].x, keypoints[i].y);
  }
  return points;
}

void L2NormalizeFeatureDescriptors(FeatureDescriptorsFloatData* descriptors) {
  descriptors->rowwise().normalize();
}

void L1RootNormalizeFeatureDescriptors(
    FeatureDescriptorsFloatData* descriptors) {
  for (Eigen::Index r = 0; r < descriptors->rows(); ++r) {
    const float norm = descriptors->row(r).lpNorm<1>();
    if (norm > 0) {
      descriptors->row(r) *= 1 / norm;
      descriptors->row(r) = descriptors->row(r).array().sqrt();
    }
  }
}

FeatureDescriptorsData FeatureDescriptorsToUnsignedByte(
    const Eigen::Ref<const FeatureDescriptorsFloatData>& descriptors) {
  FeatureDescriptorsData descriptors_unsigned_byte(descriptors.rows(),
                                                   descriptors.cols());
  for (Eigen::Index r = 0; r < descriptors.rows(); ++r) {
    for (Eigen::Index c = 0; c < descriptors.cols(); ++c) {
      const float scaled_value = std::round(512.0f * descriptors(r, c));
      descriptors_unsigned_byte(r, c) =
          TruncateCast<float, uint8_t>(scaled_value);
    }
  }
  return descriptors_unsigned_byte;
}

void ExtractTopScaleFeatures(FeatureKeypoints* keypoints,
                             FeatureDescriptors* descriptors,
                             const size_t num_features) {
  THROW_CHECK_EQ(keypoints->size(), descriptors->data.rows());
  THROW_CHECK_GT(num_features, 0);

  if (static_cast<size_t>(descriptors->data.rows()) <= num_features) {
    return;
  }

  std::vector<std::pair<size_t, float>> scales;
  scales.reserve(keypoints->size());
  for (size_t i = 0; i < keypoints->size(); ++i) {
    scales.emplace_back(i, (*keypoints)[i].ComputeScale());
  }

  std::partial_sort(scales.begin(),
                    scales.begin() + num_features,
                    scales.end(),
                    [](const std::pair<size_t, float>& scale1,
                       const std::pair<size_t, float>& scale2) {
                      return scale1.second > scale2.second;
                    });

  FeatureKeypoints top_scale_keypoints(num_features);
  FeatureDescriptors top_scale_descriptors;
  top_scale_descriptors.data.resize(num_features, descriptors->data.cols());
  top_scale_descriptors.type = descriptors->type;
  for (size_t i = 0; i < num_features; ++i) {
    top_scale_keypoints[i] = (*keypoints)[scales[i].first];
    top_scale_descriptors.data.row(i) = descriptors->data.row(scales[i].first);
  }

  *keypoints = std::move(top_scale_keypoints);
  *descriptors = std::move(top_scale_descriptors);
}

namespace {

std::vector<float> HWCToPaddedCHW(const uint8_t* data,
                                  int width,
                                  int height,
                                  int pitch,
                                  int padded_width,
                                  int padded_height) {
  THROW_CHECK_NOTNULL(data);
  THROW_CHECK_GT(width, 0);
  THROW_CHECK_GT(height, 0);
  THROW_CHECK_GE(pitch, 3LL * width);
  THROW_CHECK_GE(padded_width, width);
  THROW_CHECK_GE(padded_height, height);

  const size_t num_pixels = static_cast<size_t>(padded_width) * padded_height;
  std::vector<float> chw(3 * num_pixels);
  for (int y = 0; y < height; ++y) {
    const uint8_t* src = data + static_cast<size_t>(y) * pitch;
    const size_t offset = static_cast<size_t>(y) * padded_width;
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        constexpr float kImageNormalization = 1.0f / 255.0f;
        chw[c * num_pixels + offset + x] = kImageNormalization * src[3 * x + c];
      }
    }
  }
  if (padded_width == width && padded_height == height) {
    return chw;
  }
  for (int c = 0; c < 3; ++c) {
    float* channel = chw.data() + c * num_pixels;
    if (padded_width > width) {
      for (int y = 0; y < height; ++y) {
        float* row = channel + static_cast<size_t>(y) * padded_width;
        std::fill_n(row + width, padded_width - width, row[width - 1]);
      }
    }
    const float* last_row =
        channel + static_cast<size_t>(height - 1) * padded_width;
    for (int y = height; y < padded_height; ++y) {
      std::copy_n(last_row,
                  padded_width,
                  channel + static_cast<size_t>(y) * padded_width);
    }
  }
  return chw;
}

}  // namespace

std::vector<float> HWCToCHW(const uint8_t* data,
                            int width,
                            int height,
                            int pitch) {
  return HWCToPaddedCHW(data, width, height, pitch, width, height);
}

std::vector<float> BitmapToCHW(const Bitmap& bitmap) {
  return BitmapToCHW(bitmap, bitmap.Width(), bitmap.Height());
}

std::vector<float> BitmapToCHW(const Bitmap& bitmap,
                               int padded_width,
                               int padded_height) {
  THROW_CHECK(bitmap.IsRGB());
  return HWCToPaddedCHW(bitmap.RowMajorData().data(),
                        bitmap.Width(),
                        bitmap.Height(),
                        bitmap.Pitch(),
                        padded_width,
                        padded_height);
}

}  // namespace colmap

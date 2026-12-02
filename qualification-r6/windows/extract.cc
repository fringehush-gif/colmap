// SPDX-License-Identifier: BSD-3-Clause

// Qualification-only public extraction driver. Not part of either PR.
#include "colmap/feature/sift.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

void Save(const std::filesystem::path &path,
          const colmap::FeatureKeypoints &keypoints,
          const colmap::FeatureDescriptors &descriptors) {
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  const uint64_t shape[] = {keypoints.size(),
                            static_cast<uint64_t>(descriptors.data.cols())};
  out.write(reinterpret_cast<const char *>(shape), sizeof(shape));
  for (const auto &k : keypoints) {
    const float fields[] = {k.x, k.y, k.a11, k.a12, k.a21, k.a22};
    out.write(reinterpret_cast<const char *>(fields), sizeof(fields));
  }
  out.write(reinterpret_cast<const char *>(descriptors.data.data()),
            descriptors.data.size());
  out.close();
}

int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  try {
    colmap::Bitmap bitmap;
    if (!bitmap.Read(argv[1], false))
      throw std::runtime_error("Image read failed");
    const std::string mode(argv[2]);
    if (mode != "ordinary" && mode != "dsp")
      return 2;
    colmap::FeatureExtractionOptions options(
        colmap::FeatureExtractorType::SIFT);
    options.num_threads = 1;
    options.use_gpu = false;
    options.sift->force_covariant_extractor = true;
    options.sift->domain_size_pooling = mode == "dsp";
    for (int pass = 0; pass < 2; ++pass) {
      colmap::FeatureKeypoints keypoints;
      colmap::FeatureDescriptors descriptors;
      const auto begin = std::chrono::steady_clock::now();
      {
        auto extractor = colmap::CreateSiftFeatureExtractor(options);
        if (!extractor ||
            !extractor->Extract(bitmap, &keypoints, &descriptors)) {
          throw std::runtime_error("Extraction failed");
        }
      }
      const auto end = std::chrono::steady_clock::now();
      if (keypoints.empty() ||
          descriptors.type != colmap::FeatureExtractorType::SIFT ||
          descriptors.data.rows() !=
              static_cast<Eigen::Index>(keypoints.size()) ||
          descriptors.data.cols() != 128) {
        throw std::runtime_error("Invalid extraction output");
      }
      Save(std::string(argv[3]) + (pass == 0 ? "-warm.bin" : "-sample.bin"),
           keypoints, descriptors);
      std::cout << std::setprecision(17) << "{\"pass\":" << pass
                << ",\"seconds\":"
                << std::chrono::duration<double>(end - begin).count()
                << ",\"features\":" << keypoints.size()
                << ",\"width\":" << bitmap.Width()
                << ",\"height\":" << bitmap.Height() << "}\n";
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

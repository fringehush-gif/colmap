// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "colmap/feature/aliked.h"
#include "colmap/feature/extractor.h"
#include "colmap/feature/matcher.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/logging.h"
#include "colmap/util/onnx.h"

#if !defined(COLMAP_ONNX_ENABLED) || !defined(COLMAP_COREML_ENABLED)
#error "This probe requires the exported ONNX and CoreML definitions"
#endif
#if defined(COLMAP_GPU_ENABLED) || defined(COLMAP_GUI_ENABLED)
#error "This probe must exercise the GUI-off, generic-GPU-off configuration"
#endif

namespace {
void Check(const bool valid, const char* message) {
  if (!valid) {
    throw std::runtime_error(message);
  }
}

void CheckSdk() {
  // Exercise an installed class whose public ABI contains Boost hash maps.
  const auto camera =
      colmap::Camera::CreateFromModelName(7, "PINHOLE", 100, 200, 100);
  colmap::Reconstruction reconstruction;
  reconstruction.AddCamera(camera);
  Check(reconstruction.NumCameras() == 1 && reconstruction.ExistsCamera(7),
        "Installed SDK camera roundtrip failed");
  Check(reconstruction.Camera(7).params == camera.params,
        "Installed SDK camera values changed");
  std::cout << "{\"gate\":\"sdk-consumer\",\"passed\":true}\n";
}

void CheckFactories(const char* aliked_path, const char* lightglue_path) {
  using namespace colmap;
  Check(SelectONNXExecutionProvider(true) == ONNXExecutionProvider::COREML,
        "CoreML was not selected by the compiled provider policy");
  FeatureExtractionOptions extraction(FeatureExtractorType::ALIKED_N16ROT);
  extraction.use_gpu = true;
  extraction.num_threads = 1;
  extraction.aliked->n16rot_model_path = aliked_path;
  extraction.aliked->max_num_features = 128;
  extraction.aliked->min_score = 0;
  Check(extraction.Check() && !extraction.RequiresOpenGL(),
        "Generic headless ALIKED admission failed");
  auto sift_extraction = FeatureExtractionOptions(FeatureExtractorType::SIFT);
  sift_extraction.use_gpu = true;
  Check(!sift_extraction.Check(),
        "Headless SIFT unexpectedly admitted GPU use");

  Bitmap image(200, 100, true);
  uint32_t state = 17;
  for (int y = 0; y < image.Height(); ++y) {
    for (int x = 0; x < image.Width(); ++x) {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      image.SetPixel(x, y,
                     BitmapColor<uint8_t>(state, state >> 8, state >> 16));
    }
  }
  const auto keypoints = std::make_shared<FeatureKeypoints>();
  const auto descriptors = std::make_shared<FeatureDescriptors>();
  auto extractor = FeatureExtractor::Create(extraction);
  Check(extractor != nullptr &&
            extractor->Extract(image, keypoints.get(), descriptors.get()),
        "Generic ALIKED factory/extraction failed");
  Check(!keypoints->empty() && keypoints->size() <= 128 &&
            descriptors->type == FeatureExtractorType::ALIKED_N16ROT &&
            descriptors->data.rows() == keypoints->size() &&
            descriptors->data.cols() == 128 * sizeof(float) &&
            descriptors->ToFloat().data.allFinite(),
        "ALIKED produced empty or invalid descriptors");
  for (const auto& point : *keypoints) {
    Check(std::isfinite(point.x) && std::isfinite(point.y) && point.x >= 0 &&
              point.x <= image.Width() && point.y >= 0 &&
              point.y <= image.Height(),
          "ALIKED keypoint outside image");
  }

  FeatureMatchingOptions matching(FeatureMatcherType::ALIKED_LIGHTGLUE);
  matching.use_gpu = true;
  matching.num_threads = 1;
  matching.aliked->lightglue.model_path = lightglue_path;
  Check(matching.Check() && !matching.RequiresOpenGL(),
        "Generic headless LightGlue admission failed");
  auto sift_matching =
      FeatureMatchingOptions(FeatureMatcherType::SIFT_BRUTEFORCE);
  sift_matching.use_gpu = true;
  Check(!sift_matching.Check(),
        "Headless SIFT matcher unexpectedly admitted GPU use");
  auto matcher = FeatureMatcher::Create(matching);
  Check(matcher != nullptr, "Generic LightGlue factory failed");
  Camera camera;
  camera.width = image.Width();
  camera.height = image.Height();
  const FeatureMatcher::Image first{1, &camera, keypoints, descriptors};
  const FeatureMatcher::Image second{2, &camera, keypoints, descriptors};
  FeatureMatches matches;
  matcher->Match(first, second, &matches);
  Check(!matches.empty(), "LightGlue self-match was empty");
  for (const auto& match : matches) {
    Check(match.point2D_idx1 == match.point2D_idx2 &&
              match.point2D_idx1 < keypoints->size(),
          "LightGlue self-match identity failed");
  }
  std::cout << "{\"gate\":\"generic-factories\",\"passed\":true,\"features\":"
            << keypoints->size() << ",\"matches\":" << matches.size()
            << ",\"requested_provider\":\"CoreML\",\"node_assignment\":\"not-"
               "exposed\"}\n";
}

void CheckProvider(const char* model_path, const char* profile_prefix,
                   Ort::Env& env) {
  const auto providers = Ort::GetAvailableProviders();
  Check(std::find(providers.begin(), providers.end(),
                  "CoreMLExecutionProvider") != providers.end(),
        "The installed ORT package does not expose CoreML");
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  options.EnableProfiling(profile_prefix);
  // A framework/provider witness, deliberately independent of GPU/ANE access.
  options.AppendExecutionProvider(
      "CoreML", {{"ModelFormat", "MLProgram"}, {"MLComputeUnits", "CPUOnly"}});
  Ort::Session session(env, model_path, options);
  Check(session.GetInputCount() == 2 && session.GetOutputCount() == 1,
        "Unexpected Add fixture input/output count");
  Ort::AllocatorWithDefaultOptions allocator;
  auto first_name = session.GetInputNameAllocated(0, allocator);
  auto second_name = session.GetInputNameAllocated(1, allocator);
  auto output_name = session.GetOutputNameAllocated(0, allocator);
  const auto shape =
      session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  Check(shape == std::vector<int64_t>({3, 4, 5}),
        "Unexpected Add fixture shape");
  std::vector<float> first(60, 1), second(60, 2);
  auto memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<Ort::Value> inputs;
  inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory, first.data(), first.size(), shape.data(), shape.size()));
  inputs.emplace_back(Ort::Value::CreateTensor<float>(
      memory, second.data(), second.size(), shape.data(), shape.size()));
  const char* input_names[] = {first_name.get(), second_name.get()};
  const char* output_names[] = {output_name.get()};
  const auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names,
                                   inputs.data(), 2, output_names, 1);
  Check(outputs[0].GetTensorTypeAndShapeInfo().GetElementCount() == 60,
        "Add output shape changed");
  const auto* values = outputs[0].GetTensorData<float>();
  Check(std::all_of(
            values, values + 60,
            [](float v) { return std::isfinite(v) && std::abs(v - 3) < 1e-6; }),
        "CoreML Add numerical result failed");
  const auto profile = session.EndProfilingAllocated(allocator);
  std::cout << "{\"gate\":\"direct-coreml-numerics\",\"passed\":true,\"compute_"
               "units\":\"CPUOnly\",\"profile\":\""
            << profile.get() << "\"}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Check(std::getenv("ORT_DISABLE_TELEMETRY") != nullptr &&
              std::string(std::getenv("ORT_DISABLE_TELEMETRY")) == "1",
          "ORT telemetry opt-out must be set before process startup");
    colmap::InitializeGlog(argv);
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "headless-integration");
    env.DisableTelemetryEvents();
    if (argc == 2 && std::string(argv[1]) == "sdk") {
      CheckSdk();
    } else if (argc == 4 && std::string(argv[1]) == "factories") {
      CheckFactories(argv[2], argv[3]);
    } else if (argc == 4 && std::string(argv[1]) == "provider") {
      CheckProvider(argv[2], argv[3], env);
    } else {
      throw std::runtime_error(
          "Usage: headless_probe sdk | factories ALIKED LIGHTGLUE | provider "
          "ADD PROFILE_PREFIX");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/fusion.h"

#include "colmap/math/math.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

// Publish the current run's staged bytes on flush, before row tasks start.
struct StagedTiles : std::stringbuf {
  int sync() override {
    bytes = str();
    return 0;
  }

  size_t Read(std::streamoff offset, size_t size, char* dst) const {
    if (offset < 0 || static_cast<size_t>(offset) > bytes.size() ||
        size > bytes.size() - static_cast<size_t>(offset)) {
      return 0;
    }
    std::memcpy(dst, bytes.data() + offset, size);
    return size;
  }

  std::string bytes;
};

TEST(StereoFusion, ParallelTraversalsShareTargetPixels) {
  const auto dir = CreateTestDir();
  CreateDirIfNotExists(dir / "sparse");
  CreateDirIfNotExists(dir / "images");
  CreateDirIfNotExists(dir / "stereo" / "depth_maps", true);
  CreateDirIfNotExists(dir / "stereo" / "normal_maps", true);

  // A fronto-parallel plane with one pixel of horizontal disparity.
  // Several row tasks in the first view project to the same target row.
  constexpr int kWidth = 512;
  constexpr int kTargetHeight = 32;
  constexpr int kHeight = 40 * kTargetHeight;
  constexpr double kFocalLength = 1024;
  Reconstruction reconstruction;
  colmap::Camera camera;
  camera.camera_id = 1;
  camera.model_id = CameraModelId::kPinhole;
  camera.width = kWidth;
  camera.height = kHeight;
  camera.params = {kFocalLength, kFocalLength, kWidth / 2., kHeight / 2.};
  reconstruction.AddCameraWithTrivialRig(camera);

  std::ofstream config(dir / "stereo" / "fusion.cfg");
  Track track;
  for (int i = 0; i < 2; ++i) {
    colmap::Image image;
    image.SetImageId(i + 1);
    image.SetName(std::to_string(i) + ".png");
    image.SetCameraId(camera.camera_id);
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>{{kWidth / 2. - i, kHeight / 2.}});
    Rigid3d pose;
    pose.translation().x() = -i / kFocalLength;
    reconstruction.AddImageWithTrivialFrame(image, pose);
    track.AddElement(image.ImageId(), 0);
    config << image.Name() << "\n";

    Bitmap bitmap(kWidth, kHeight, true);
    bitmap.Fill(BitmapColor<uint8_t>(64, 64, 64));
    bitmap.Write(dir / "images" / image.Name());
    const int height = i == 0 ? kHeight : kTargetHeight;
    const auto filename = image.Name() + ".geometric.bin";
    Mat<float> depths(kWidth, height, 1);
    depths.Fill(1.0f);
    depths.Write(dir / "stereo" / "depth_maps" / filename);
    Mat<float> normals(kWidth, height, 3);
    normals.Fill(0.0f);
    std::fill_n(normals.GetPtr() + 2 * kWidth * height, kWidth * height, 1.0f);
    normals.Write(dir / "stereo" / "normal_maps" / filename);
  }
  config.close();
  reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), track);
  reconstruction.Write(dir / "sparse");

  StereoFusionOptions options;
  options.num_threads = 4;
  options.min_num_pixels = 2;
  options.max_num_pixels = 2;
  auto check = [&]() {
    StereoFusion fusion(options, dir, "COLMAP", "", "geometric");
    fusion.Run();

    // Each point needs one pixel from each view. Only the last target
    // column is unreachable, and no target pixel can support two points.
    EXPECT_EQ(fusion.GetFusedPoints().size(), (kWidth - 1) * kTargetHeight);
  };
  check();

  // Repeat with a full grid and sparse target. The duplicate names exercise
  // loader deduplication and reach the eager packing threshold for four
  // workers.
  std::ofstream repeated(dir / "stereo" / "fusion.cfg", std::ios::app);
  for (int i = 0; i < 3; ++i) {
    repeated << "0.png\n1.png\n";
  }
  repeated.close();
  Mat<float> depths(kWidth, kHeight, 1);
  depths.Fill(-1.0f);
  std::fill_n(depths.GetPtr(), kWidth * kTargetHeight, 1.0f);
  depths.Write(dir / "stereo" / "depth_maps" / "1.png.geometric.bin");
  Mat<float> normals(kWidth, kHeight, 3);
  normals.Fill(0.0f);
  std::fill_n(
      normals.GetPtr() + 2 * kWidth * kHeight, kWidth * kTargetHeight, 1.0f);
  normals.Write(dir / "stereo" / "normal_maps" / "1.png.geometric.bin");
  check();

  // Tiled reads must keep a sampled block alive across concurrent evictions.
  options.cache_size = 0.001;
  StereoFusion tiled(options, dir, "COLMAP", "", "geometric");
  std::stringstream scratch;
  tiled.RunWithTileCache(scratch);
  EXPECT_EQ(tiled.GetFusedPoints().size(), (kWidth - 1) * kTargetHeight);

  StagedTiles staged;
  std::iostream stream(&staged);
  std::atomic<size_t> reads{0};
  tiled.RunWithTileReader(
      stream, [&](std::streamoff offset, size_t n, char* dst) {
        ++reads;
        return staged.Read(offset, n, dst);
      });
  EXPECT_GT(reads.load(), 0);
  EXPECT_EQ(tiled.GetFusedPoints().size(), (kWidth - 1) * kTargetHeight);
}

TEST(StereoFusion, Integration) {
  const auto temp_dir = CreateTestDir();
  CreateDirIfNotExists(temp_dir / "sparse");
  CreateDirIfNotExists(temp_dir / "images");
  CreateDirIfNotExists(temp_dir / "stereo");
  CreateDirIfNotExists(temp_dir / "stereo" / "depth_maps");
  CreateDirIfNotExists(temp_dir / "stereo" / "normal_maps");

  // Create synthetic reconstruction with 2 overlapping images.
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.camera_width = 70;
  synthetic_dataset_options.camera_height = 66;
  Reconstruction reconstruction;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  reconstruction.Write(temp_dir / "sparse");

  // Create depth maps, normal maps, and consistency graphs for both images.
  std::vector<std::string> image_names;
  for (const auto& [image_id, image] : reconstruction.Images()) {
    image_names.push_back(image.Name());

    // Create depth map with constant depth.
    Mat<float> depth_map(synthetic_dataset_options.camera_width,
                         synthetic_dataset_options.camera_height,
                         1);
    depth_map.Fill(5.0f);
    depth_map.Write(temp_dir / "stereo" / "depth_maps" /
                    (image.Name() + ".geometric.bin"));

    // Create normal map pointing in z direction.
    Mat<float> normal_map(synthetic_dataset_options.camera_width,
                          synthetic_dataset_options.camera_height,
                          3);
    const size_t num_pixels = normal_map.GetHeight() * normal_map.GetWidth();
    std::fill_n(normal_map.GetPtr() + 2 * num_pixels, num_pixels, 1.0f);
    normal_map.Write(temp_dir / "stereo" / "normal_maps" /
                     (image.Name() + ".geometric.bin"));

    // Create bitmap.
    Bitmap bitmap(synthetic_dataset_options.camera_width,
                  synthetic_dataset_options.camera_height,
                  true);
    bitmap.Fill(BitmapColor<uint8_t>(0, 64, 128));
    bitmap.Write(temp_dir / "images" / image.Name());
  }

  // Write fusion config
  std::ofstream fusion_cfg(temp_dir / "stereo" / "fusion.cfg");
  for (const auto& name : image_names) {
    fusion_cfg << name << "\n";
  }
  fusion_cfg.close();

  // Run fusion
  StereoFusionOptions options;
  options.min_num_pixels = 1;
  options.max_num_pixels = 100;
  options.max_traversal_depth = 10;
  options.check_num_images = 10;
  options.use_cache = false;

  StereoFusion fusion(options, temp_dir, "COLMAP", "", "geometric");
  fusion.Run();

  // Verify that some points were fused
  const auto& fused_points = fusion.GetFusedPoints();
  const auto& visibility = fusion.GetFusedPointsVisibility();

  EXPECT_GT(fused_points.size(), 0);
  EXPECT_EQ(fused_points.size(), visibility.size());

  for (const auto& point : fused_points) {
    EXPECT_GT(point.x, -10.0f);
    EXPECT_LT(point.x, 10.0f);
    EXPECT_GT(point.y, -10.0f);
    EXPECT_LT(point.y, 10.0f);
    EXPECT_GT(point.z, -10.0f);
    EXPECT_LT(point.z, 10.0f);
    EXPECT_EQ(point.r, 0);
    EXPECT_EQ(point.g, 64);
    EXPECT_EQ(point.b, 128);
    EXPECT_FLOAT_EQ(
        point.nx * point.nx + point.ny * point.ny + point.nz * point.nz, 1.0f);
  }

  for (const auto& vis : visibility) {
    EXPECT_GT(vis.size(), 0);
  }

  bool stop_checked = false;
  StereoFusion cancelled_fusion(options, temp_dir, "COLMAP", "", "geometric");
  cancelled_fusion.SetCheckIfStoppedFunc([&stop_checked]() {
    stop_checked = true;
    return true;
  });
  cancelled_fusion.Run();
  EXPECT_TRUE(stop_checked);
  EXPECT_TRUE(cancelled_fusion.GetFusedPoints().empty());

  // A stop between roots still publishes the completed worker outputs.
  options.num_threads = 1;
  options.max_num_pixels = 1;
  const size_t num_pixels = synthetic_dataset_options.camera_width *
                            synthetic_dataset_options.camera_height;
  for (const bool use_cache : {false, true}) {
    options.use_cache = use_cache;
    StereoFusion partial(options, temp_dir, "COLMAP", "", "geometric");
    int polls = 0;
    partial.SetCheckIfStoppedFunc([&polls]() { return ++polls >= 3; });
    partial.Run();
    EXPECT_EQ(partial.GetFusedPoints().size(), num_pixels);
    EXPECT_EQ(partial.GetFusedPointsVisibility(),
              std::vector<std::vector<int>>(num_pixels, std::vector<int>{0}));
  }

  // Exercise sparse, dense and empty inputs, including a partial final block.
  const auto dir = temp_dir / "stereo";
  const auto name = image_names[0] + ".geometric.bin";
  const auto bitmap_path = temp_dir / "images" / image_names[0];
  Bitmap bitmap;
  ASSERT_TRUE(bitmap.Read(bitmap_path, true));
  ASSERT_TRUE(bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(17, 83, 201)));
  ASSERT_TRUE(bitmap.SetPixel(bitmap.Width() - 1,
                              bitmap.Height() - 1,
                              BitmapColor<uint8_t>(199, 61, 27)));
  ASSERT_TRUE(bitmap.Write(bitmap_path));
  Mat<float> normals(bitmap.Width(), bitmap.Height(), 3);
  normals.Read(dir / "normal_maps" / name);
  normals.GetPtr()[1] = 0.6f;
  normals.GetPtr()[2 * num_pixels + 1] = 0.8f;
  normals.GetPtr()[2 * num_pixels - 1] = -0.8f;
  normals.GetPtr()[3 * num_pixels - 1] = 0.6f;
  normals.Write(dir / "normal_maps" / name);
  const size_t limit = num_pixels * 3 / 4;
  for (const size_t live :
       {size_t{0}, size_t{1}, num_pixels / 2, limit, limit + 1}) {
    Mat<float> depth(synthetic_dataset_options.camera_width,
                     synthetic_dataset_options.camera_height,
                     1);
    depth.Fill(-1.0f);
    for (size_t i = 0; i < std::min(live, num_pixels / 2); ++i) {
      // A lone sample in the bottom-right tile exercises the raw fallback.
      depth.GetPtr()[live == 1 ? num_pixels - 1 : 2 * i + 1] = 5.0f;
    }
    for (size_t i = 0; i + num_pixels / 2 < live; ++i) {
      depth.GetPtr()[2 * i] = 5.0f;
    }
    depth.Write(dir / "depth_maps" / name);

    auto run = [&](bool cached) {
      options.use_cache = cached;
      StereoFusion f(options, temp_dir, "COLMAP", "", "geometric");
      f.Run();
      EXPECT_EQ(f.GetFusedPoints().size(), num_pixels + live);
      const auto ply = temp_dir / (cached ? "cached.ply" : "eager.ply");
      WriteBinaryPlyPoints(ply.string(), f.GetFusedPoints());
      WritePointsVisibility(ply.string() + ".vis",
                            f.GetFusedPointsVisibility());
    };
    run(true);
    run(false);
    // Exercise both tile sizes with partial right and bottom edges.
    options.cache_size = live == limit ? 0.001 : 1.0;
    StereoFusion tiled(options, temp_dir, "COLMAP", "", "geometric");
    std::stringstream scratch;
    tiled.RunWithTileCache(scratch);
#ifdef COLMAP_FUSION_ZSTD_ENABLED
    // Even the second image alone needs 19 bytes per pixel without compression.
    EXPECT_LT(scratch.tellp(), std::streamoff(num_pixels * 19));
#endif
    const auto path = (temp_dir / "tiled.ply").string();
    WriteBinaryPlyPoints(path, tiled.GetFusedPoints());
    WritePointsVisibility(path + ".vis", tiled.GetFusedPointsVisibility());
    if (live == limit) {
      EXPECT_THROW(tiled.RunWithTileCache(scratch), std::exception);
      // Even if all tiles fit in one batch, the final write can fail.
      struct ShortWrite : std::stringbuf {
        std::streamsize xsputn(const char*, std::streamsize n) override {
          return n - 1;
        }
      } short_write;
      std::iostream failed(&short_write);
      EXPECT_THROW(tiled.RunWithTileCache(failed), std::exception);
      std::stringstream write_only(std::ios::out);
      EXPECT_THROW(tiled.RunWithTileCache(write_only), std::exception);
      std::stringstream truncated;
      EXPECT_THROW(tiled.RunWithTileReader(
                       truncated, [](std::streamoff, size_t n, char*) {
                         return n - 1;
                       }),
                   std::exception);
      EXPECT_TRUE(tiled.GetFusedPoints().empty());
      EXPECT_TRUE(tiled.GetFusedPointsVisibility().empty());
      StagedTiles staged;
      std::iostream stream(&staged);
      tiled.RunWithTileReader(
          stream, [&](std::streamoff offset, size_t n, char* dst) {
            return staged.Read(offset, n, dst);
          });
      const auto direct = (temp_dir / "direct.ply").string();
      WriteBinaryPlyPoints(direct, tiled.GetFusedPoints());
      WritePointsVisibility(direct + ".vis", tiled.GetFusedPointsVisibility());
      tiled.Run();
      EXPECT_EQ(tiled.GetFusedPoints().size(), num_pixels + live);
    }
    for (const char* suffix : {".ply", ".ply.vis"}) {
      auto read = [&](const std::string& prefix) {
        std::ifstream file(temp_dir / (prefix + suffix), std::ios::binary);
        EXPECT_TRUE(file);
        return std::string(std::istreambuf_iterator<char>(file),
                           std::istreambuf_iterator<char>());
      };
      EXPECT_EQ(read("cached"), read("eager"));
      EXPECT_EQ(read("tiled"), read("eager"));
      if (live == limit) {
        EXPECT_EQ(read("direct"), read("eager"));
      }
    }
  }
}

TEST(ReadPointsVisibility, RoundTrip) {
  const auto test_dir = CreateTestDir();
  const auto vis_path = test_dir / "test.vis";

  std::vector<std::vector<int>> expected = {
      {0, 1, 2},
      {1, 3},
      {},
      {0, 2, 3, 4},
  };
  WritePointsVisibility(vis_path, expected);

  const auto actual = ReadPointsVisibility(vis_path, expected.size());

  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    ASSERT_EQ(actual[i].size(), expected[i].size());
    for (size_t j = 0; j < expected[i].size(); ++j) {
      EXPECT_EQ(actual[i][j], expected[i][j]);
    }
  }
}

TEST(ReadPointsVisibility, SizeMismatch) {
  const auto test_dir = CreateTestDir();
  const auto vis_path = test_dir / "test.vis";

  std::vector<std::vector<int>> data = {{0, 1}, {2}};
  WritePointsVisibility(vis_path, data);

  EXPECT_THROW(ReadPointsVisibility(vis_path, 5), std::invalid_argument);
}

TEST(StereoFusion, Rotation180Invariance) {
  const size_t width = 40;
  const size_t height = 30;
  const double focal_length = 100.0;
  const double cx = 18.0;
  const double cy = 12.0;

  const int test_col = 12;
  const int test_row = 8;
  const float test_depth = 5.0f;

  auto CreateWorkspace = [&](const std::filesystem::path& dir,
                             const double cam_cx,
                             const double cam_cy,
                             const Rigid3d& cam_from_world,
                             const int col,
                             const int row) {
    CreateDirIfNotExists(dir / "sparse");
    CreateDirIfNotExists(dir / "images");
    CreateDirIfNotExists(dir / "stereo");
    CreateDirIfNotExists(dir / "stereo" / "depth_maps");
    CreateDirIfNotExists(dir / "stereo" / "normal_maps");

    Reconstruction reconstruction;
    colmap::Camera camera;
    camera.camera_id = 1;
    camera.model_id = CameraModelId::kPinhole;
    camera.width = width;
    camera.height = height;
    camera.params = {focal_length, focal_length, cam_cx, cam_cy};
    reconstruction.AddCameraWithTrivialRig(camera);

    colmap::Image image;
    image.SetImageId(1);
    image.SetName("image.png");
    image.SetCameraId(1);
    reconstruction.AddImageWithTrivialFrame(image, cam_from_world);
    reconstruction.Write(dir / "sparse");

    Mat<float> depth_map(width, height, 1);
    depth_map.Fill(0.0f);
    // The earlier seed has a zero normal and must not affect the next point.
    depth_map.Set(row, col - 1, 0, 2 * test_depth);
    depth_map.Set(row, col, 0, test_depth);
    depth_map.Write(dir / "stereo" / "depth_maps" / "image.png.geometric.bin");

    Mat<float> normal_map(width, height, 3);
    normal_map.Fill(0.0f);
    normal_map.Set(row, col, 2, 1.0f);
    normal_map.Write(dir / "stereo" / "normal_maps" /
                     "image.png.geometric.bin");

    Bitmap bitmap(width, height, true);
    bitmap.Fill(BitmapColor<uint8_t>(100, 100, 100));
    bitmap.Write(dir / "images" / "image.png");

    std::ofstream fusion_cfg(dir / "stereo" / "fusion.cfg");
    fusion_cfg << "image.png\n";
    fusion_cfg.close();
  };

  const auto temp_dir1 = CreateTestDir();
  CreateWorkspace(temp_dir1, cx, cy, Rigid3d(), test_col, test_row);

  const auto temp_dir2 = CreateTestDir();
  const Eigen::Quaterniond q_z180(
      Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitZ()));
  CreateWorkspace(temp_dir2,
                  width - cx,
                  height - cy,
                  Rigid3d(q_z180, Eigen::Vector3d::Zero()),
                  width - 1 - test_col,
                  height - 1 - test_row);

  StereoFusionOptions options;
  options.min_num_pixels = 1;
  options.max_num_pixels = 100;
  options.use_cache = false;

  StereoFusion fusion1(options, temp_dir1, "COLMAP", "", "geometric");
  fusion1.Run();

  StereoFusion fusion2(options, temp_dir2, "COLMAP", "", "geometric");
  fusion2.Run();

  const auto& points1 = fusion1.GetFusedPoints();
  const auto& points2 = fusion2.GetFusedPoints();

  ASSERT_EQ(points1.size(), 1);
  ASSERT_EQ(points2.size(), 1);

  // Expected 3D point using pixel center at (col + 0.5, row + 0.5).
  const float expected_x = test_depth * (test_col + 0.5f - cx) / focal_length;
  const float expected_y = test_depth * (test_row + 0.5f - cy) / focal_length;
  const float expected_z = test_depth;

  EXPECT_NEAR(points1[0].x, expected_x, 1e-5f);
  EXPECT_NEAR(points1[0].y, expected_y, 1e-5f);
  EXPECT_NEAR(points1[0].z, expected_z, 1e-5f);

  EXPECT_NEAR(points2[0].x, expected_x, 1e-5f);
  EXPECT_NEAR(points2[0].y, expected_y, 1e-5f);
  EXPECT_NEAR(points2[0].z, expected_z, 1e-5f);

  EXPECT_NEAR(points1[0].x, points2[0].x, 1e-5f);
  EXPECT_NEAR(points1[0].y, points2[0].y, 1e-5f);
  EXPECT_NEAR(points1[0].z, points2[0].z, 1e-5f);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/texture_mapping.h"

#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace colmap {
namespace mvs {
namespace {

// Create a 2-triangle quad mesh (4 vertices, 2 faces).
// Quad in XY plane at Z=0, from (0,0,0) to (1,1,0).
PlyMesh MakeTriangleMesh() {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 1.0f, 0.0f),
      PlyMeshVertex(0.0f, 1.0f, 0.0f),
  };
  mesh.faces = {
      PlyMeshFace(0, 1, 2),
      PlyMeshFace(0, 2, 3),
  };
  return mesh;
}

// Create a camera looking down -Z at the XY plane.
// Camera at (0.5, 0.5, 5), looking toward origin along -Z in world.
// In COLMAP convention: P_cam = R * P_world + T, camera looks along +Z_cam.
// To look along -Z_world, use 180° rotation around X: R maps -Z_world to
// +Z_cam.
Image MakeTestImage(int width, int height, const BitmapColor<uint8_t>& color) {
  // K: focal length = width, principal point at center.
  float K[9] = {0};
  K[0] = static_cast<float>(width);          // fx
  K[4] = static_cast<float>(height);         // fy
  K[2] = static_cast<float>(width) / 2.0f;   // cx
  K[5] = static_cast<float>(height) / 2.0f;  // cy
  K[8] = 1.0f;

  // R: 180° rotation around X-axis. Row-major: [1,0,0, 0,-1,0, 0,0,-1].
  // This makes the camera look along -Z in world, with +Y up.
  float R[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};

  // C = (0.5, 0.5, 5), T = -R*C.
  // T = -[1,0,0;0,-1,0;0,0,-1] * [0.5,0.5,5] = [-0.5, 0.5, 5]
  float T[3] = {-0.5f, 0.5f, 5.0f};

  Image image("test_image.png",
              static_cast<size_t>(width),
              static_cast<size_t>(height),
              K,
              R,
              T);

  Bitmap bitmap(width, height, /*as_rgb=*/true);
  bitmap.Fill(color);
  image.SetBitmap(std::move(bitmap));

  return image;
}

// Create a camera where the mesh at Z=0 is behind the camera.
// Camera at (0.5, 0.5, -5), looking along -Z in world (away from mesh).
Image MakeBehindCameraImage(int width, int height) {
  float K[9] = {0};
  K[0] = static_cast<float>(width);
  K[4] = static_cast<float>(height);
  K[2] = static_cast<float>(width) / 2.0f;
  K[5] = static_cast<float>(height) / 2.0f;
  K[8] = 1.0f;

  // R: 180° around X, looks along -Z in world.
  float R[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};

  // C = (0.5, 0.5, -5), T = -R*C = [-0.5, 0.5, -5]
  float T[3] = {-0.5f, 0.5f, -5.0f};

  Image image("behind.png",
              static_cast<size_t>(width),
              static_cast<size_t>(height),
              K,
              R,
              T);

  Bitmap bitmap(width, height, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  image.SetBitmap(std::move(bitmap));

  return image;
}

// Create a camera that views the mesh at a very grazing angle.
// Camera nearly in-plane with XY mesh, at (0.5, 0.5, 0.01), looking along -Z.
Image MakeGrazingAngleImage(int width, int height) {
  float K[9] = {0};
  K[0] = static_cast<float>(width);
  K[4] = static_cast<float>(height);
  K[2] = static_cast<float>(width) / 2.0f;
  K[5] = static_cast<float>(height) / 2.0f;
  K[8] = 1.0f;

  // R: 180° around X.
  float R[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};

  // C = (0.5, 0.5, 0.01), T = -R*C = [-0.5, 0.5, 0.01]
  float T[3] = {-0.5f, 0.5f, 0.01f};

  Image image("grazing.png",
              static_cast<size_t>(width),
              static_cast<size_t>(height),
              K,
              R,
              T);

  Bitmap bitmap(width, height, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(128));
  image.SetBitmap(std::move(bitmap));

  return image;
}

// Create a 4-face pyramid mesh.
PlyMesh MakePyramidMesh() {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 1.0f, 0.0f),
      PlyMeshVertex(0.0f, 1.0f, 0.0f),
      PlyMeshVertex(0.5f, 0.5f, 1.0f),
  };
  mesh.faces = {
      PlyMeshFace(0, 1, 4),
      PlyMeshFace(1, 2, 4),
      PlyMeshFace(2, 3, 4),
      PlyMeshFace(3, 0, 4),
  };
  return mesh;
}

// Create a 12-face cube mesh (2 triangles per face).
PlyMesh MakeCubeMesh() {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0, 0, 0),
      PlyMeshVertex(1, 0, 0),
      PlyMeshVertex(1, 1, 0),
      PlyMeshVertex(0, 1, 0),
      PlyMeshVertex(0, 0, 1),
      PlyMeshVertex(1, 0, 1),
      PlyMeshVertex(1, 1, 1),
      PlyMeshVertex(0, 1, 1),
  };
  mesh.faces = {
      // Front (Z=0): 0,2,1 and 0,3,2
      PlyMeshFace(0, 2, 1),
      PlyMeshFace(0, 3, 2),
      // Back (Z=1): 4,5,6 and 4,6,7
      PlyMeshFace(4, 5, 6),
      PlyMeshFace(4, 6, 7),
      // Left (X=0): 0,7,3 and 0,4,7
      PlyMeshFace(0, 7, 3),
      PlyMeshFace(0, 4, 7),
      // Right (X=1): 1,6,5 and 1,2,6
      PlyMeshFace(1, 6, 5),
      PlyMeshFace(1, 2, 6),
      // Bottom (Y=0): 0,5,4 and 0,1,5
      PlyMeshFace(0, 5, 4),
      PlyMeshFace(0, 1, 5),
      // Top (Y=1): 3,6,2 and 3,7,6
      PlyMeshFace(3, 6, 2),
      PlyMeshFace(3, 7, 6),
  };
  return mesh;
}

TEST(MeshTextureMapping, EndToEnd) {
  const PlyMesh mesh = MakeTriangleMesh();
  const BitmapColor<uint8_t> red(200, 50, 50);
  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, red));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);

  // Check basic properties.
  EXPECT_GT(result.atlas_width, 0);
  EXPECT_GT(result.atlas_height, 0);
  EXPECT_EQ(result.face_uvs.size(), mesh.faces.size() * 6);
  EXPECT_EQ(result.face_view_ids.size(), mesh.faces.size());

  // Both faces should be assigned to view 0.
  EXPECT_EQ(result.face_view_ids[0], 0);
  EXPECT_EQ(result.face_view_ids[1], 0);

  // All UVs should be in [0, 1].
  for (size_t i = 0; i < result.face_uvs.size(); ++i) {
    EXPECT_GE(result.face_uvs[i], 0.0f);
    EXPECT_LE(result.face_uvs[i], 1.0f);
  }

  // Atlas should contain approximately the red color.
  // Check a pixel that should be baked.
  bool found_colored_pixel = false;
  for (int y = 0; y < result.atlas_height && !found_colored_pixel; ++y) {
    for (int x = 0; x < result.atlas_width && !found_colored_pixel; ++x) {
      const auto color = result.texture_atlas.GetPixel(x, y);
      if (color && color->r > 100 && color->g < 150 && color->b < 150) {
        found_colored_pixel = true;
      }
    }
  }
  EXPECT_TRUE(found_colored_pixel);
}

TEST(MeshTextureMapping, EmptyMesh) {
  PlyMesh mesh;
  std::vector<Image> images;
  images.push_back(MakeTestImage(64, 64, BitmapColor<uint8_t>(128)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;

  const auto result = MeshTextureMapping(mesh, images, options);

  EXPECT_EQ(result.atlas_width, 0);
  EXPECT_EQ(result.atlas_height, 0);
  EXPECT_TRUE(result.face_uvs.empty());
  EXPECT_TRUE(result.face_view_ids.empty());
}

TEST(MeshTextureMapping, NoVisibleFaces) {
  const PlyMesh mesh = MakeTriangleMesh();
  std::vector<Image> images;
  images.push_back(MakeBehindCameraImage(256, 256));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;

  const auto result = MeshTextureMapping(mesh, images, options);

  // All faces should be unassigned.
  for (size_t i = 0; i < result.face_view_ids.size(); ++i) {
    EXPECT_EQ(result.face_view_ids[i], -1);
  }
}

TEST(MeshTextureMapping, SingleFaceSingleView) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, BitmapColor<uint8_t>(100, 200, 50)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);
  EXPECT_EQ(result.face_view_ids[0], 0);
}

TEST(MeshTextureMapping, SingleFaceTwoViews) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  // Image 0: closer camera -> larger projected area.
  auto img_close = MakeTestImage(256, 256, BitmapColor<uint8_t>(255, 0, 0));

  // Image 1: farther camera -> smaller projected area.
  float K[9] = {0};
  K[0] = 256.0f;
  K[4] = 256.0f;
  K[2] = 128.0f;
  K[5] = 128.0f;
  K[8] = 1.0f;
  // R: 180° around X, same orientation as MakeTestImage.
  float R[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};
  // C = (0.5, 0.5, 20), T = -R*C = [-0.5, 0.5, 20]
  float T[3] = {-0.5f, 0.5f, 20.0f};
  Image img_far("far.png", 256, 256, K, R, T);
  Bitmap bitmap(256, 256, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0, 255, 0));
  img_far.SetBitmap(std::move(bitmap));

  std::vector<Image> images = {img_close, img_far};

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);

  // Should pick the closer camera (view 0) as it has larger projected area.
  EXPECT_EQ(result.face_view_ids[0], 0);
}

TEST(MeshTextureMapping, FaceBehindCamera) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  std::vector<Image> images;
  images.push_back(MakeBehindCameraImage(256, 256));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;

  const auto result = MeshTextureMapping(mesh, images, options);
  EXPECT_EQ(result.face_view_ids[0], -1);
}

TEST(MeshTextureMapping, GrazingAngleRejected) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  std::vector<Image> images;
  images.push_back(MakeGrazingAngleImage(256, 256));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  // Set high threshold to reject grazing angles.
  options.min_cos_normal_angle = 0.9;

  const auto result = MeshTextureMapping(mesh, images, options);
  EXPECT_EQ(result.face_view_ids[0], -1);
}

TEST(MeshTextureMapping, NeighborSmoothing) {
  // Create a strip mesh centered around (0.5, 0.5) so all faces are visible.
  // Smaller extent so all vertices project within image bounds.
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.0f, 1.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
      PlyMeshVertex(1.0f, 1.0f, 0.0f),
  };
  mesh.faces = {
      PlyMeshFace(0, 1, 4),
      PlyMeshFace(0, 4, 3),
      PlyMeshFace(1, 2, 5),
      PlyMeshFace(1, 5, 4),
  };

  // Both views see all faces.
  auto img0 = MakeTestImage(512, 512, BitmapColor<uint8_t>(255, 0, 0));
  auto img1 = MakeTestImage(512, 512, BitmapColor<uint8_t>(0, 255, 0));

  std::vector<Image> images = {img0, img1};

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 3;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);

  // After smoothing, all faces should be assigned since they're all visible.
  int assigned = 0;
  for (size_t i = 0; i < result.face_view_ids.size(); ++i) {
    if (result.face_view_ids[i] >= 0) ++assigned;
  }
  EXPECT_EQ(assigned, static_cast<int>(mesh.faces.size()));

  // All assigned faces should have the same view (smoothing promotes
  // uniformity).
  int first_view = result.face_view_ids[0];
  for (size_t i = 1; i < result.face_view_ids.size(); ++i) {
    EXPECT_EQ(result.face_view_ids[i], first_view);
  }
}

TEST(MeshTextureMapping, CubeAdjacency) {
  // Verify the cube mesh produces faces with proper adjacency
  // by running the full pipeline.
  const PlyMesh mesh = MakeCubeMesh();
  std::vector<Image> images;

  // Camera looking at front face.
  images.push_back(MakeTestImage(512, 512, BitmapColor<uint8_t>(200, 100, 50)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;
  options.min_visible_vertices = 1;

  const auto result = MeshTextureMapping(mesh, images, options);

  // At least the front-facing triangles should be assigned.
  EXPECT_EQ(result.face_view_ids.size(), 12u);
  int assigned = 0;
  for (int v : result.face_view_ids) {
    if (v >= 0) ++assigned;
  }
  EXPECT_GT(assigned, 0);
}

TEST(MeshTextureMapping, UVRange) {
  const PlyMesh mesh = MakeTriangleMesh();
  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, BitmapColor<uint8_t>(128)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);

  for (size_t i = 0; i < result.face_uvs.size(); ++i) {
    EXPECT_GE(result.face_uvs[i], 0.0f) << "UV index " << i;
    EXPECT_LE(result.face_uvs[i], 1.0f) << "UV index " << i;
  }
}

TEST(MeshTextureMapping, BakeSolidColor) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  const BitmapColor<uint8_t> src_color(180, 90, 45);
  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, src_color));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);

  // Find baked pixels and verify they match the source color.
  int baked_count = 0;
  for (int y = 0; y < result.atlas_height; ++y) {
    for (int x = 0; x < result.atlas_width; ++x) {
      const auto color = result.texture_atlas.GetPixel(x, y);
      ASSERT_TRUE(color.has_value());
      if (color->r != 0 || color->g != 0 || color->b != 0) {
        // Due to bilinear interpolation, allow some tolerance.
        EXPECT_NEAR(color->r, src_color.r, 5);
        EXPECT_NEAR(color->g, src_color.g, 5);
        EXPECT_NEAR(color->b, src_color.b, 5);
        ++baked_count;
      }
    }
  }
  EXPECT_GT(baked_count, 0);
}

TEST(MeshTextureMapping, InpaintFillsNearbyPixels) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, BitmapColor<uint8_t>(200, 100, 50)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 3;

  const auto result_inpaint = MeshTextureMapping(mesh, images, options);

  // Without inpainting for comparison.
  options.inpaint_radius = 0;
  const auto result_no_inpaint = MeshTextureMapping(mesh, images, options);

  // Count non-black pixels. Inpainted result should have more.
  int count_inpaint = 0, count_no_inpaint = 0;
  for (int y = 0; y < result_inpaint.atlas_height; ++y) {
    for (int x = 0; x < result_inpaint.atlas_width; ++x) {
      const auto color = result_inpaint.texture_atlas.GetPixel(x, y);
      if (color && (color->r != 0 || color->g != 0 || color->b != 0)) {
        ++count_inpaint;
      }
    }
  }
  for (int y = 0; y < result_no_inpaint.atlas_height; ++y) {
    for (int x = 0; x < result_no_inpaint.atlas_width; ++x) {
      const auto color = result_no_inpaint.texture_atlas.GetPixel(x, y);
      if (color && (color->r != 0 || color->g != 0 || color->b != 0)) {
        ++count_no_inpaint;
      }
    }
  }
  EXPECT_GT(count_inpaint, count_no_inpaint);
}

TEST(MeshTextureMapping, InpaintDoesNotOverwriteBaked) {
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(0.0f, 0.0f, 0.0f),
      PlyMeshVertex(1.0f, 0.0f, 0.0f),
      PlyMeshVertex(0.5f, 1.0f, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  const BitmapColor<uint8_t> src_color(200, 100, 50);
  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, src_color));

  // Run without inpainting.
  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;
  const auto result_base = MeshTextureMapping(mesh, images, options);

  // Run with inpainting.
  options.inpaint_radius = 5;
  const auto result_inpaint = MeshTextureMapping(mesh, images, options);

  // Check that baked pixels are unchanged.
  for (int y = 0; y < result_base.atlas_height; ++y) {
    for (int x = 0; x < result_base.atlas_width; ++x) {
      const auto base_color = result_base.texture_atlas.GetPixel(x, y);
      const auto inpaint_color = result_inpaint.texture_atlas.GetPixel(x, y);
      ASSERT_TRUE(base_color.has_value());
      ASSERT_TRUE(inpaint_color.has_value());
      if (base_color->r != 0 || base_color->g != 0 || base_color->b != 0) {
        EXPECT_EQ(base_color->r, inpaint_color->r);
        EXPECT_EQ(base_color->g, inpaint_color->g);
        EXPECT_EQ(base_color->b, inpaint_color->b);
      }
    }
  }
}

TEST(MeshTextureMapping, GlobalColorCorrectionNoSeams) {
  // Single view, single region -> no seams -> no correction applied.
  PlyMesh mesh = MakeTriangleMesh();
  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, BitmapColor<uint8_t>(150)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = true;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result_with_cc = MeshTextureMapping(mesh, images, options);

  options.apply_color_correction = false;
  const auto result_without_cc = MeshTextureMapping(mesh, images, options);

  // Results should be identical since there are no seams.
  EXPECT_EQ(result_with_cc.atlas_width, result_without_cc.atlas_width);
  EXPECT_EQ(result_with_cc.atlas_height, result_without_cc.atlas_height);

  for (int y = 0; y < result_with_cc.atlas_height; ++y) {
    for (int x = 0; x < result_with_cc.atlas_width; ++x) {
      const auto c1 = result_with_cc.texture_atlas.GetPixel(x, y);
      const auto c2 = result_without_cc.texture_atlas.GetPixel(x, y);
      ASSERT_TRUE(c1.has_value());
      ASSERT_TRUE(c2.has_value());
      EXPECT_EQ(c1->r, c2->r);
      EXPECT_EQ(c1->g, c2->g);
      EXPECT_EQ(c1->b, c2->b);
    }
  }
}

std::array<Eigen::Vector2d, 3> AtlasTriangle(
    const MeshTextureMappingResult& mapping, const size_t face) {
  std::array<Eigen::Vector2d, 3> vertices;
  for (size_t i = 0; i < vertices.size(); ++i) {
    vertices[i] = {
        mapping.face_uvs[6 * face + 2 * i] * mapping.atlas_width,
        (1.0 - mapping.face_uvs[6 * face + 2 * i + 1]) * mapping.atlas_height};
  }
  return vertices;
}

Eigen::Vector3d PixelWeights(const std::array<Eigen::Vector2d, 3>& triangle,
                             const Eigen::Vector2i& pixel) {
  const Eigen::Vector2d ab = triangle[1] - triangle[0];
  const Eigen::Vector2d ac = triangle[2] - triangle[0];
  const Eigen::Vector2d q =
      pixel.cast<double>() + Eigen::Vector2d::Constant(0.5) - triangle[0];
  const double area = ab.x() * ac.y() - ab.y() * ac.x();
  const double b = (q.x() * ac.y() - q.y() * ac.x()) / area;
  const double c = (ab.x() * q.y() - ab.y() * q.x()) / area;
  return {1 - b - c, b, c};
}

void ExpectCorrectedPixel(const MeshTextureMappingResult& base,
                          const MeshTextureMappingResult& corrected,
                          const Eigen::Vector2i& pixel,
                          const BitmapColor<uint8_t>& color,
                          const Eigen::Vector3d& offset) {
  ASSERT_EQ(base.texture_atlas.GetPixel(pixel.x(), pixel.y()), color);
  const auto actual = corrected.texture_atlas.GetPixel(pixel.x(), pixel.y());
  ASSERT_TRUE(actual);
  // UV normalization and interpolation can shift the final byte by one.
  EXPECT_NEAR(actual->r, std::floor(color.r + offset.x()), 1);
  EXPECT_NEAR(actual->g, std::floor(color.g + offset.y()), 1);
  EXPECT_NEAR(actual->b, std::floor(color.b + offset.z()), 1);
}

TEST(MeshTextureMapping, GlobalColorCorrectionMatchesAnalyticSeam) {
  PlyMesh mesh;
  mesh.vertices = {PlyMeshVertex(0, 0, 0),
                   PlyMeshVertex(1, 0, 0),
                   PlyMeshVertex(0, 1, 0),
                   PlyMeshVertex(0, 0, 1),
                   PlyMeshVertex(0.5f, 0.5f, 0)};
  const std::array<std::array<size_t, 3>, 3> face_vertices = {
      {{0, 1, 4}, {0, 4, 2}, {1, 0, 3}}};
  for (const auto& vertices : face_vertices) {
    mesh.faces.emplace_back(vertices[0], vertices[1], vertices[2]);
  }
  const float K[9] = {64, 0, 32, 0, 64, 32, 0, 0, 1};
  const float R_front[9] = {1, 0, 0, 0, -1, 0, 0, 0, -1};
  const float R_side[9] = {1, 0, 0, 0, 0, 1, 0, -1, 0};
  const float T_side[3] = {-0.5f, -0.5f, 5};
  const std::array<BitmapColor<uint8_t>, 2> colors = {
      BitmapColor<uint8_t>(30, 100, 200), BitmapColor<uint8_t>(210, 60, 80)};
  constexpr double kRegularization = 2;
  // The two-region system gives (other - own) / (2 + regularization).
  const Eigen::Vector3d front_offset =
      Eigen::Vector3d(180, -40, -120) / (2 + kRegularization);

  // Move one or both front seam projections into the half-pixel margin,
  // where the vertices remain visible but bilinear sampling fails.
  for (const int missing_endpoints : {0, 1, 2}) {
    SCOPED_TRACE(missing_endpoints);
    const float T_front[3] = {missing_endpoints == 1 ? -2.48046875f : -0.5f,
                              missing_endpoints == 2 ? 2.48046875f : 0.5f,
                              5};
    std::vector<Image> images;
    images.emplace_back("front.png", 64, 64, K, R_front, T_front);
    images.emplace_back("side.png", 64, 64, K, R_side, T_side);
    for (size_t i = 0; i < images.size(); ++i) {
      Bitmap bitmap(64, 64, /*as_rgb=*/true);
      bitmap.Fill(colors[i]);
      images[i].SetBitmap(std::move(bitmap));
    }

    MeshTextureMappingOptions options;
    options.min_cos_normal_angle = 0.5;
    options.view_selection_smoothing_iterations = 0;
    options.inpaint_radius = 0;
    options.num_threads = 1;
    options.apply_color_correction = false;
    const auto base = MeshTextureMapping(mesh, images, options);
    ASSERT_EQ(base.face_view_ids, (std::vector<int>{0, 0, 1}));
    const auto& base_pixels = base.texture_atlas.RowMajorData();
    options.apply_color_correction = true;
    options.color_correction_regularization = kRegularization;
    const auto result = MeshTextureMapping(mesh, images, options);
    ASSERT_EQ(result.face_view_ids, base.face_view_ids);
    ASSERT_EQ(result.face_uvs, base.face_uvs);
    ASSERT_EQ(result.atlas_width, base.atlas_width);
    ASSERT_EQ(result.atlas_height, base.atlas_height);

    if (missing_endpoints == 2) {
      EXPECT_EQ(result.texture_atlas.RowMajorData(), base_pixels);
      // A subnormal diagonal can overflow its inverse with a zero RHS.
      options.color_correction_regularization =
          std::numeric_limits<double>::denorm_min();
      EXPECT_EQ(MeshTextureMapping(mesh, images, options)
                    .texture_atlas.RowMajorData(),
                base_pixels);
      continue;
    }

    const auto triangle = AtlasTriangle(base, 0);
    // Sample the shared edge when both endpoints have observations. For a
    // missing endpoint, stay inside the face and check the remaining sample.
    const Eigen::Vector2d point =
        missing_endpoints == 0
            ? Eigen::Vector2d((triangle[0] + triangle[2]) / 2)
            : Eigen::Vector2d((triangle[0] + triangle[1] + triangle[2]) / 3);
    const Eigen::Vector2i pixel = point.array().floor().cast<int>();
    const auto weights = PixelWeights(triangle, pixel);
    ASSERT_GE(weights.minCoeff(), -1e-4);
    if (missing_endpoints == 0) {
      ASSERT_GE(PixelWeights(AtlasTriangle(base, 1), pixel).minCoeff(), -1e-4);
    }
    const double observed_weight =
        weights[1] + (missing_endpoints == 0 ? weights[0] : 0);
    ExpectCorrectedPixel(
        base, result, pixel, colors[0], observed_weight * front_offset);
  }
}

TEST(MeshTextureMapping, GlobalColorCorrectionInteriorAndRepeatedSeams) {
  // Two tessellated sheets meet along one edge. Internal seam vertices have
  // two observations of the same region pair; the endpoints have only one.
  static constexpr size_t kSide = 2;
  PlyMesh mesh;
  for (size_t region = 0; region < 2; ++region) {
    const auto vertex = [region](const size_t x, const size_t y) {
      if (region == 0 || y == 0) return y * (kSide + 1) + x;
      return (kSide + 1) * (kSide + 1) + (y - 1) * (kSide + 1) + x;
    };
    for (size_t y = region; y <= kSide; ++y) {
      for (size_t x = 0; x <= kSide; ++x) {
        mesh.vertices.emplace_back(
            static_cast<float>(x) / kSide,
            region == 0 ? static_cast<float>(y) / kSide : 0,
            region == 1 ? static_cast<float>(y) / kSide : 0);
      }
    }
    for (size_t y = 0; y < kSide; ++y) {
      for (size_t x = 0; x < kSide; ++x) {
        const size_t a = vertex(x, y);
        const size_t b = vertex(x + 1, y);
        const size_t c = vertex(x, y + 1);
        const size_t d = vertex(x + 1, y + 1);
        mesh.faces.emplace_back(region == 0 ? a : b, region == 0 ? b : a, c);
        mesh.faces.emplace_back(region == 0 ? b : d, region == 0 ? d : b, c);
      }
    }
  }
  const std::array<BitmapColor<uint8_t>, 2> colors = {
      BitmapColor<uint8_t>(30, 100, 200), BitmapColor<uint8_t>(210, 60, 80)};
  std::vector<Image> images;
  images.push_back(MakeTestImage(128, 128, colors[0]));
  const float K[9] = {128, 0, 64, 0, 128, 64, 0, 0, 1};
  const float R[9] = {1, 0, 0, 0, 0, 1, 0, -1, 0};
  const float T[3] = {-0.5f, -0.5f, 5};
  images.emplace_back("side.png", 128, 128, K, R, T);
  Bitmap side_image(128, 128, /*as_rgb=*/true);
  side_image.Fill(colors[1]);
  images.back().SetBitmap(std::move(side_image));

  MeshTextureMappingOptions options;
  options.min_cos_normal_angle = 0.5;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;
  options.num_threads = 1;
  options.apply_color_correction = false;
  const auto base = MeshTextureMapping(mesh, images, options);
  std::vector<int> expected_views(mesh.faces.size(), 0);
  std::fill(
      expected_views.begin() + 2 * kSide * kSide, expected_views.end(), 1);
  ASSERT_EQ(base.face_view_ids, expected_views);
  options.apply_color_correction = true;
  options.color_correction_regularization = 2;
  const auto result = MeshTextureMapping(mesh, images, options);
  ASSERT_EQ(result.face_view_ids, base.face_view_ids);
  ASSERT_EQ(result.face_uvs, base.face_uvs);
  ASSERT_EQ(result.atlas_width, base.atlas_width);
  ASSERT_EQ(result.atlas_height, base.atlas_height);

  // Front faces 0 and 1 sample the seam endpoint and its twice-observed
  // neighbor. The next row has no seam vertices. Sample both seam colors.
  for (const size_t fi : {size_t{0}, size_t{1}, 2 * kSide, 2 * kSide * kSide}) {
    SCOPED_TRACE(fi);
    const auto triangle = AtlasTriangle(base, fi);
    const Eigen::Vector2d center =
        (triangle[0] + triangle[1] + triangle[2]) / 3;
    const Eigen::Vector2i pixel = center.array().floor().cast<int>();
    const auto weights = PixelWeights(triangle, pixel);
    ASSERT_GT(weights.minCoeff(), 0);
    const auto& face = mesh.faces[fi];
    const std::array<size_t, 3> vertices = {
        face.vertex_idx1, face.vertex_idx2, face.vertex_idx3};
    double factor = 0;
    for (size_t vi = 0; vi < vertices.size(); ++vi) {
      if (vertices[vi] <= kSide) {
        // m/(2*m+beta), with m=1 on the edge endpoints and 2 in between.
        factor += weights[vi] * (vertices[vi] == 1 ? 1.0 / 3 : 1.0 / 4);
      }
    }
    const int view = expected_views[fi];
    ExpectCorrectedPixel(
        base,
        result,
        pixel,
        colors[view],
        (view == 0 ? factor : -factor) * Eigen::Vector3d(180, -40, -120));
    if (fi == 2 * kSide) {
      EXPECT_EQ(result.texture_atlas.GetPixel(pixel.x(), pixel.y()),
                colors[view]);
    }
  }
}

TEST(MeshTextureMapping, PyramidMultiFace) {
  const PlyMesh mesh = MakePyramidMesh();
  std::vector<Image> images;
  images.push_back(
      MakeTestImage(512, 512, BitmapColor<uint8_t>(100, 150, 200)));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;
  options.min_visible_vertices = 1;

  const auto result = MeshTextureMapping(mesh, images, options);
  EXPECT_EQ(result.face_view_ids.size(), 4u);
  EXPECT_EQ(result.face_uvs.size(), 24u);

  // At least some faces should be assigned.
  int assigned = 0;
  for (int v : result.face_view_ids) {
    if (v >= 0) ++assigned;
  }
  EXPECT_GT(assigned, 0);
}

TEST(MeshTextureMapping, SamplesAtPixelCenters) {
  // With the MakeTestImage camera (fx = fy = 256, cx = cy = 128,
  // R = 180-degree rotation about X, C = (0.5, 0.5, 5)), these vertices
  // project exactly onto source texel centers: V0 -> (100.5, 100.5),
  // V1 -> (100.5, 110.5), V2 -> (110.5, 100.5). All values are exactly
  // representable in floating point, so the projections are exact.
  PlyMesh mesh;
  mesh.vertices = {
      PlyMeshVertex(-19.0f / 512, 531.0f / 512, 0.0f),
      PlyMeshVertex(-19.0f / 512, 431.0f / 512, 0.0f),
      PlyMeshVertex(81.0f / 512, 531.0f / 512, 0.0f),
  };
  mesh.faces = {PlyMeshFace(0, 1, 2)};

  // Source image: white texel at (100, 100), black elsewhere.
  std::vector<Image> images;
  images.push_back(MakeTestImage(256, 256, BitmapColor<uint8_t>(0)));
  Bitmap bitmap(256, 256, /*as_rgb=*/true);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  bitmap.SetPixel(100, 100, BitmapColor<uint8_t>(255));
  images.back().SetBitmap(std::move(bitmap));

  MeshTextureMappingOptions options;
  options.apply_color_correction = false;
  options.view_selection_smoothing_iterations = 0;
  options.inpaint_radius = 0;

  const auto result = MeshTextureMapping(mesh, images, options);
  ASSERT_EQ(result.face_view_ids.size(), 1u);
  ASSERT_EQ(result.face_view_ids[0], 0);
  ASSERT_EQ(result.face_uvs.size(), 6u);

  // The atlas texel under vertex 0 must reproduce the white source texel.
  // Without the 0.5 sampling correction it samples gray instead.
  const int px = static_cast<int>(
      std::round(result.face_uvs[0] * result.atlas_width - 0.5));
  const int py = static_cast<int>(
      std::round((1.0f - result.face_uvs[1]) * result.atlas_height - 0.5));
  const auto color = result.texture_atlas.GetPixel(px, py);
  ASSERT_TRUE(color.has_value());
  EXPECT_EQ(color->r, 255);
  EXPECT_EQ(color->g, 255);
  EXPECT_EQ(color->b, 255);
}

}  // namespace
}  // namespace mvs
}  // namespace colmap

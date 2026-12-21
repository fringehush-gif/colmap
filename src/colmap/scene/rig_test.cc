// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/rig.h"

#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/math/random_eigen.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/testing.h"

#include <fstream>
#include <limits>
#include <locale>
#include <tuple>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

std::filesystem::path WriteTestConfig(const std::string& config) {
  const auto file_path = CreateTestDir() / "config.json";
  std::ofstream file(file_path);
  file << config << '\n';
  return file_path;
}

// Custom numpunct facet that uses comma as decimal separator, for testing
// locale independence without requiring a specific system locale.
struct CommaDecimalFacet : std::numpunct<char> {
 protected:
  char do_decimal_point() const override { return ','; }
};

TEST(ReadRigConfig, Empty) {
  EXPECT_THAT(ReadRigConfig(WriteTestConfig("[]")), testing::IsEmpty());
}

TEST(ReadRigConfig, InvalidJson) {
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig("")));
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig("[{")));
}

TEST(ReadRigConfig, MissingImagePrefix) {
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig(R"(
          [
            {
              "cameras": [
                {
                    "ref_sensor": true,
                }
              ]
            }
          ]
          )")));
}

TEST(ReadRigConfig, InvalidRefSensor) {
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig(R"(
          [
            {
              "cameras": [
                {
                    "image_prefix": "rig1/camera1/",
                    "ref_sensor": true,
                },
                {
                    "image_prefix": "rig1/camera2/",
                    "ref_sensor": true,
                }
              ]
            }
          ]
          )")));
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig(R"(
              [
                {
                  "cameras": [
                    {
                        "image_prefix": "rig1/camera1/",
                    },
                    {
                        "image_prefix": "rig1/camera2/",
                    }
                  ]
                }
              ]
              )")));
}

TEST(ReadRigConfig, Nominal) {
  const std::vector<RigConfig> configs = ReadRigConfig(WriteTestConfig(R"(
[
  {
    "cameras": [
      {
          "image_prefix": "rig1/camera1/",
          "ref_sensor": true,
          "camera_model_name": "OPENCV",
          "camera_params": [640, 480, 320, 240, 0.1, 0.2, 0.3, 0.4]
      },
      {
          "image_prefix": "rig1/camera2/",
          "cam_from_rig_rotation": [0, 1, 0, 0],
          "cam_from_rig_translation": [1, 2, 3]
      }
    ]
  },
  {
    "cameras": [
      {
          "image_prefix": "rig2/camera1/",
          "ref_sensor": true
      },
      {
          "image_prefix": "rig2/camera2/"
      }
    ]
  }
]
)"));
  ASSERT_EQ(configs.size(), 2);
  ASSERT_EQ(configs[0].cameras.size(), 2);
  ASSERT_EQ(configs[1].cameras.size(), 2);

  EXPECT_EQ(configs[0].cameras[0].image_prefix, "rig1/camera1/");
  EXPECT_TRUE(configs[0].cameras[0].ref_sensor);
  ASSERT_FALSE(configs[0].cameras[0].cam_from_rig.has_value());
  ASSERT_TRUE(configs[0].cameras[0].camera.has_value());
  EXPECT_EQ(configs[0].cameras[0].camera->model_id, CameraModelId::kOpenCV);
  EXPECT_TRUE(configs[0].cameras[0].camera->HasPriorFocalLength());
  EXPECT_EQ(configs[0].cameras[0].camera->source, CameraSource::USER);
  EXPECT_THAT(configs[0].cameras[0].camera->params,
              testing::ElementsAre(640, 480, 320, 240, 0.1, 0.2, 0.3, 0.4));

  EXPECT_EQ(configs[0].cameras[1].image_prefix, "rig1/camera2/");
  EXPECT_FALSE(configs[0].cameras[1].ref_sensor);
  ASSERT_TRUE(configs[0].cameras[1].cam_from_rig.has_value());
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->rotation().coeffs(),
            Eigen::Vector4d(1, 0, 0, 0));
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->translation(),
            Eigen::Vector3d(1, 2, 3));
  ASSERT_FALSE(configs[0].cameras[1].camera.has_value());

  EXPECT_EQ(configs[1].cameras[0].image_prefix, "rig2/camera1/");
  EXPECT_TRUE(configs[1].cameras[0].ref_sensor);
  ASSERT_FALSE(configs[1].cameras[0].cam_from_rig.has_value());
  ASSERT_FALSE(configs[1].cameras[0].camera.has_value());

  EXPECT_EQ(configs[1].cameras[1].image_prefix, "rig2/camera2/");
  EXPECT_FALSE(configs[1].cameras[1].ref_sensor);
  ASSERT_FALSE(configs[1].cameras[1].cam_from_rig.has_value());
  ASSERT_FALSE(configs[1].cameras[1].camera.has_value());
}

TEST(ReadRigConfig, LocaleIndependence) {
  // Install a global locale that uses comma as decimal separator.
  const std::locale original_locale = std::locale::global(
      std::locale(std::locale::classic(), new CommaDecimalFacet));

  const std::vector<RigConfig> configs = ReadRigConfig(WriteTestConfig(R"(
[
  {
    "cameras": [
      {
          "image_prefix": "rig1/camera1/",
          "ref_sensor": true,
          "camera_model_name": "OPENCV",
          "camera_params": [640.5, 480.25, 320.125, 240.0625, 0.1, 0.2, 0.3, 0.4]
      },
      {
          "image_prefix": "rig1/camera2/",
          "cam_from_rig_rotation": [0.5, 0.5, 0.5, 0.5],
          "cam_from_rig_translation": [1.5, 2.25, 3.125]
      }
    ]
  }
]
)"));
  ASSERT_EQ(configs.size(), 1);
  ASSERT_EQ(configs[0].cameras.size(), 2);

  ASSERT_TRUE(configs[0].cameras[0].camera.has_value());
  EXPECT_THAT(configs[0].cameras[0].camera->params,
              testing::ElementsAre(
                  640.5, 480.25, 320.125, 240.0625, 0.1, 0.2, 0.3, 0.4));

  ASSERT_TRUE(configs[0].cameras[1].cam_from_rig.has_value());
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->rotation().coeffs(),
            Eigen::Vector4d(0.5, 0.5, 0.5, 0.5));
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->translation(),
            Eigen::Vector3d(1.5, 2.25, 3.125));

  // Restore original locale.
  std::locale::global(original_locale);
}

void CreateTestData(int num_frames,
                    int num_cameras_per_rig,
                    Database* database,
                    Reconstruction* reconstruction) {
  // Create a synthetic dataset with one trivial rig per camera, so that the
  // images of each camera in the rig config have their own camera.
  SyntheticDatasetOptions options;
  options.num_rigs = num_cameras_per_rig;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = num_frames;
  SynthesizeDataset(options, reconstruction, database);

  // Manually overwrite the image names to match the expected rig config.
  std::map<camera_t, int> camera_id_to_idx;
  std::map<camera_t, int> camera_id_to_num_images;
  for (auto& image : database->ReadAllImages()) {
    const int camera_idx =
        camera_id_to_idx
            .emplace(image.CameraId(),
                     static_cast<int>(camera_id_to_idx.size()))
            .first->second;
    const int frame_idx = ++camera_id_to_num_images[image.CameraId()];
    image.SetName("camera" + std::to_string(camera_idx) + "_frame" +
                  std::to_string(frame_idx));
    reconstruction->Image(image.ImageId()).SetName(image.Name());
    database->UpdateImage(image);
  }
}

TEST(ApplyRigConfig, WithReconstruction) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRegFrames(), 5);
}

TEST(ApplyRigConfig, WithDifferingDatabaseAndReconstructionIds) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  // Create a reconstruction with differing rig/camera/frame/image ids.
  Reconstruction differing_reconstruction;
  for (const auto& [_, camera] : reconstruction.Cameras()) {
    auto differing_camera = camera;
    differing_camera.camera_id = camera.camera_id + 1;
    differing_reconstruction.AddCamera(differing_camera);
  }
  for (const auto& [_, rig] : reconstruction.Rigs()) {
    Rig differing_rig;
    differing_rig.SetRigId(rig.RigId() + 1);
    differing_rig.AddRefSensor(
        sensor_t(rig.RefSensorId().type, rig.RefSensorId().id + 1));
    for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      differing_rig.AddSensor(sensor_t(sensor_id.type, sensor_id.id + 1),
                              sensor_from_rig);
    }
    differing_reconstruction.AddRig(differing_rig);
  }
  for (const auto& [_, frame] : reconstruction.Frames()) {
    auto differing_frame = frame;
    differing_frame.ResetRigPtr();
    differing_frame.SetFrameId(frame.FrameId() + 1);
    differing_frame.SetRigId(frame.RigId() + 1);
    differing_frame.ClearDataIds();
    for (auto& data_id : frame.DataIds()) {
      differing_frame.AddDataId(
          data_t(sensor_t(data_id.sensor_id.type, data_id.sensor_id.id + 1),
                 data_id.id + 1));
    }
    differing_reconstruction.AddFrame(differing_frame);
  }
  for (const auto& [_, image] : reconstruction.Images()) {
    auto differing_image = image;
    differing_image.ResetCameraPtr();
    differing_image.ResetFramePtr();
    differing_image.SetImageId(image.ImageId() + 1);
    differing_image.SetCameraId(image.CameraId() + 1);
    differing_image.SetFrameId(image.FrameId() + 1);
    differing_reconstruction.AddImage(differing_image);
  }

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";
  camera2.camera =
      Camera::CreateFromModelId(2, CameraModelId::kOpenCV, 2.0, 1024, 768);
  camera2.camera->source = CameraSource::USER;
  const Camera unchanged_camera = differing_reconstruction.Camera(2);
  Camera exif_camera = database->ReadCamera(2);
  exif_camera.source = CameraSource::EXIF;
  exif_camera.params[0] += 100;
  database->UpdateCamera(exif_camera);
  differing_reconstruction.Camera(3).source = CameraSource::EXIF;

  const auto rigs = database->ReadAllRigs();
  const auto frames = database->ReadAllFrames();
  const auto cameras = database->ReadAllCameras();
  const auto reconstruction_cameras = differing_reconstruction.Cameras();
  const auto registered_frames = differing_reconstruction.RegFrameIds();
  const double focal = camera2.camera->params[0];
  camera2.camera->params[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THAT(
      [&] { ApplyRigConfig(configs, *database, &differing_reconstruction); },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Invalid camera parameters")));
  EXPECT_EQ(database->ReadAllRigs(), rigs);
  EXPECT_EQ(database->ReadAllFrames(), frames);
  EXPECT_EQ(database->ReadAllCameras(), cameras);
  EXPECT_EQ(differing_reconstruction.Cameras(), reconstruction_cameras);
  EXPECT_EQ(differing_reconstruction.RegFrameIds(), registered_frames);
  camera2.camera->params[0] = focal;

  ApplyRigConfig(configs, *database, &differing_reconstruction);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  EXPECT_EQ(differing_reconstruction.NumRigs(), 1);
  EXPECT_EQ(differing_reconstruction.NumFrames(), 5);
  EXPECT_EQ(differing_reconstruction.NumRegFrames(), 5);
  EXPECT_EQ(differing_reconstruction.Camera(2), unchanged_camera);
  Camera expected_camera = *camera2.camera;
  expected_camera.camera_id = 3;
  EXPECT_EQ(differing_reconstruction.Camera(3), expected_camera);
  EXPECT_EQ(database->ReadCamera(2), camera2.camera);
  EXPECT_EQ(database->ReadCamera(2, CameraSource::EXIF), exif_camera);
}

TEST(ApplyRigConfig, UpdatesBothDatabaseCamerasSharingIntrinsics) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  const auto make_camera = [](camera_t id, double focal) {
    Camera camera = Camera::CreateFromModelId(
        id, CameraModelId::kSimplePinhole, focal, 64, 48);
    camera.source = CameraSource::EXIF;
    return camera;
  };
  for (const camera_t id : {1, 2, 3}) {
    database->WriteCamera(make_camera(id, 80), /*use_camera_id=*/true);
  }
  reconstruction.AddCameraWithTrivialRig(make_camera(10, 100));
  reconstruction.AddCameraWithTrivialRig(make_camera(20, 120));
  const auto add_image = [&](image_t id,
                             const char* name,
                             camera_t database_camera_id,
                             camera_t reconstruction_camera_id) {
    Image image;
    image.SetImageId(id);
    image.SetName(name);
    image.SetCameraId(database_camera_id);
    database->WriteImage(image, /*use_image_id=*/true);
    image.SetCameraId(reconstruction_camera_id);
    reconstruction.AddImageWithTrivialFrame(std::move(image), Rigid3d());
  };
  add_image(1, "ref_1", 1, 10);
  add_image(2, "ref_2", 1, 10);
  add_image(3, "left_1", 2, 20);
  add_image(4, "right_2", 3, 20);

  // The two database sensors each contribute to a different frame. Sharing
  // their input reconstruction calibration does not duplicate a frame sensor.
  RigConfig config;
  config.cameras.resize(3);
  config.cameras[0].image_prefix = "ref_";
  config.cameras[0].ref_sensor = true;
  config.cameras[1].image_prefix = "left_";
  config.cameras[2].image_prefix = "right_";
  ASSERT_NO_THROW(ApplyRigConfig({config}, *database, &reconstruction));
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 2);
  EXPECT_EQ(reconstruction.NumRegFrames(), 2);
  EXPECT_DOUBLE_EQ(database->ReadCamera(1).FocalLength(), 100);
  EXPECT_DOUBLE_EQ(database->ReadCamera(2).FocalLength(), 120);
  EXPECT_DOUBLE_EQ(database->ReadCamera(3).FocalLength(), 120);
}

TEST(ApplyRigConfig, WithPartialReconstruction) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  // Trivial frames 1-5 hold the camera0_ images and 6-10 the camera1_ images.
  reconstruction.DeRegisterFrame(1);
  reconstruction.DeRegisterFrame(6);
  // De-register only one image in the frame.
  // The other image allows us to register the frame.
  reconstruction.DeRegisterFrame(7);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRegFrames(), 4);
}

TEST(ApplyRigConfig, WithoutReconstruction) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";
  camera2.camera =
      Camera::CreateFromModelId(2, CameraModelId::kOpenCV, 2.0, 1024, 768);
  camera2.cam_from_rig =
      Rigid3d(RandomEigenQuaterniond(), RandomEigenVectord<3>());

  const auto frames = database->ReadAllFrames();
  const double last_param = camera2.camera->params.back();
  camera2.camera->params.pop_back();
  EXPECT_THAT([&] { ApplyRigConfig(configs, *database); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("Invalid camera parameters")));
  ASSERT_EQ(database->ReadAllFrames(), frames);
  camera2.camera->params.push_back(last_param);

  ApplyRigConfig(configs, *database);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  const auto [sensor_id2, sensor2_from_rig] =
      *database->ReadAllRigs().at(0).NonRefSensors().begin();
  EXPECT_EQ(sensor2_from_rig.value().rotation().coeffs(),
            camera2.cam_from_rig.value().rotation().coeffs());
  EXPECT_EQ(sensor2_from_rig.value().translation(),
            camera2.cam_from_rig.value().translation());
  EXPECT_EQ(database->ReadCamera(sensor_id2.id), camera2.camera);
}

TEST(ApplyRigConfig, RejectsCameraSharedBetweenSensors) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(/*num_frames=*/2,
                 /*num_cameras_per_rig=*/2,
                 database.get(),
                 &reconstruction);

  std::vector<RigConfig> configs(2);
  auto& camera = configs[0].cameras.emplace_back();
  camera.image_prefix = "camera0_";
  camera.ref_sensor = true;
  camera.camera =
      Camera::CreateFromModelId(1, CameraModelId::kOpenCV, 2.0, 1024, 768);
  camera.camera->source = CameraSource::USER;

  // Reject the second rig only after the first rig and camera are prepared.
  // These prefixes split images of one camera between two rig sensors.
  auto& camera1 = configs[1].cameras.emplace_back();
  camera1.image_prefix = "camera1_frame1";
  camera1.ref_sensor = true;
  auto& camera2 = configs[1].cameras.emplace_back();
  camera2.image_prefix = "camera1_frame2";

  const auto rigs = database->ReadAllRigs();
  const auto frames = database->ReadAllFrames();
  const auto cameras = database->ReadAllCameras();
  const auto reconstruction_cameras = reconstruction.Cameras();
  EXPECT_THAT([&] { ApplyRigConfig(configs, *database, &reconstruction); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("share camera")));
  EXPECT_EQ(database->ReadAllRigs(), rigs);
  EXPECT_EQ(database->ReadAllFrames(), frames);
  EXPECT_EQ(database->ReadAllCameras(), cameras);
  EXPECT_EQ(reconstruction.Cameras(), reconstruction_cameras);
}

TEST(ApplyRigConfig, PreservesCalibrationSourcesAcrossConfigs) {
  for (const auto& [with_reconstruction, infer_user, explicit_first] :
       {std::tuple{false, false, false},
        std::tuple{false, false, true},
        std::tuple{true, false, false},
        std::tuple{true, false, true},
        std::tuple{true, true, false},
        std::tuple{true, true, true}}) {
    SCOPED_TRACE(with_reconstruction);
    SCOPED_TRACE(infer_user);
    SCOPED_TRACE(explicit_first);
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    Reconstruction reconstruction;
    const auto camera = [](camera_t id, double focal, CameraSource source) {
      auto result = Camera::CreateFromModelId(
          id, CameraModelId::kSimplePinhole, focal, 64, 48);
      result.source = source;
      return result;
    };
    const Camera exif = camera(2, 100, CameraSource::EXIF);
    const Camera user = camera(2, 300, CameraSource::USER);
    const Camera reference = camera(3, 80, CameraSource::EXIF);
    database->WriteCamera(camera(2, 80, CameraSource::EXIF),
                          /*use_camera_id=*/true);
    database->WriteCamera(reference, /*use_camera_id=*/true);
    const auto sensor = [&](const char* prefix,
                            const Camera& calibration,
                            const camera_t reconstruction_id,
                            const bool ref,
                            const bool explicit_calibration) {
      Image image;
      image.SetName(std::string(prefix) + "1");
      image.SetCameraId(calibration.camera_id);
      image.SetImageId(database->WriteImage(image));
      if (with_reconstruction) {
        Camera reconstruction_camera = calibration;
        reconstruction_camera.camera_id = reconstruction_id;
        reconstruction.AddCameraWithTrivialRig(reconstruction_camera);
        image.SetCameraId(reconstruction_id);
        reconstruction.AddImageWithTrivialFrame(std::move(image), Rigid3d());
      }
      decltype(RigConfig::cameras)::value_type config;
      config.image_prefix = prefix;
      config.ref_sensor = ref;
      if (explicit_calibration) {
        config.camera = calibration;
      }
      return config;
    };
    const auto left = sensor("left_", exif, 20, true, true);
    const auto ref = sensor("ref_", reference, 22, true, false);
    const auto right = sensor("right_", user, 21, false, !infer_user);
    RigConfig first;
    first.cameras = {left};
    RigConfig second;
    second.cameras = {ref, right};
    const std::vector<RigConfig> configs =
        explicit_first ? std::vector<RigConfig>{first, second}
                       : std::vector<RigConfig>{second, first};
    ApplyRigConfig(
        configs, *database, with_reconstruction ? &reconstruction : nullptr);
    EXPECT_EQ(database->ReadCamera(2, CameraSource::EXIF), exif);
    EXPECT_EQ(database->ReadCamera(2, CameraSource::USER), user);
    if (with_reconstruction) {
      EXPECT_DOUBLE_EQ(reconstruction.Camera(20).FocalLength(), 100);
      EXPECT_EQ(reconstruction.Camera(20).source, CameraSource::EXIF);
      EXPECT_DOUBLE_EQ(reconstruction.Camera(21).FocalLength(), 300);
      EXPECT_EQ(reconstruction.Camera(21).source, CameraSource::USER);
    }
  }
}

TEST(ApplyRigConfig, RejectsSharedReferenceSensorBeforeWriting) {
  for (const bool explicit_first : {true, false}) {
    SCOPED_TRACE(explicit_first);
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    Reconstruction reconstruction;
    CreateTestData(2, 1, database.get(), &reconstruction);
    RigConfig explicit_config;
    explicit_config.cameras.resize(1);
    explicit_config.cameras.front().image_prefix = "camera0_frame1";
    explicit_config.cameras.front().ref_sensor = true;
    explicit_config.cameras.front().camera = Camera::CreateFromModelId(
        1, CameraModelId::kSimplePinhole, 300, 64, 48, CameraSource::USER);
    RigConfig inferred;
    inferred.cameras.resize(1);
    inferred.cameras.front().image_prefix = "camera0_frame2";
    inferred.cameras.front().ref_sensor = true;
    const std::vector<RigConfig> configs =
        explicit_first ? std::vector<RigConfig>{explicit_config, inferred}
                       : std::vector<RigConfig>{inferred, explicit_config};
    const auto rigs = database->ReadAllRigs();
    const auto frames = database->ReadAllFrames();
    const auto cameras = database->ReadAllCameras();
    const auto reconstruction_cameras = reconstruction.Cameras();
    const auto registered_frames = reconstruction.RegFrameIds();
    EXPECT_ANY_THROW(ApplyRigConfig(configs, *database, &reconstruction));
    EXPECT_EQ(database->ReadAllRigs(), rigs);
    EXPECT_EQ(database->ReadAllFrames(), frames);
    EXPECT_EQ(database->ReadAllCameras(), cameras);
    EXPECT_EQ(reconstruction.Cameras(), reconstruction_cameras);
    EXPECT_EQ(reconstruction.RegFrameIds(), registered_frames);
  }
}

TEST(ApplyRigConfig, RejectsUnmatchedReconstructionImageBeforeWriting) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/1,
      /*num_cameras_per_rig=*/1,
      database.get(),
      &reconstruction);
  const auto image = database->ReadAllImages().at(0);
  reconstruction.Image(image.ImageId()).SetName("missing_from_database.png");

  const auto rigs = database->ReadAllRigs();
  const auto frames = database->ReadAllFrames();
  EXPECT_THAT(
      [&] { ApplyRigConfig({}, *database, &reconstruction); },
      testing::ThrowsMessage<std::invalid_argument>(testing::HasSubstr(
          "Every reconstruction image must have a matching database image")));
  EXPECT_EQ(database->ReadAllRigs(), rigs);
  EXPECT_EQ(database->ReadAllFrames(), frames);
}

TEST(ApplyRigConfig, WithUnconfiguredSingleAndConfiguredMultiCameraRigs) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 3;
  options.num_frames_per_rig = 5;
  SynthesizeDataset(options, &reconstruction, database.get());

  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 3;
  SynthesizeDataset(options, &reconstruction, database.get());

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera000001_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera000002_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(database->NumRigs(), 3);
  EXPECT_EQ(database->NumFrames(), 13);
  EXPECT_EQ(reconstruction.NumRigs(), 3);
  EXPECT_EQ(reconstruction.NumFrames(), 13);
  EXPECT_EQ(reconstruction.NumRegFrames(), 13);
  for (const Frame& frame : database->ReadAllFrames()) {
    ASSERT_TRUE(reconstruction.ExistsFrame(frame.FrameId()));
    EXPECT_EQ(reconstruction.Frame(frame.FrameId()).RigId(), frame.RigId());
  }

  int num_non_trivial_rigs = 0;
  for (const auto& rig : database->ReadAllRigs()) {
    num_non_trivial_rigs += rig.NumSensors() > 1;
  }
  EXPECT_EQ(num_non_trivial_rigs, 1);

  int num_non_trivial_frames = 0;
  for (const auto& rig : database->ReadAllFrames()) {
    num_non_trivial_frames += rig.NumDataIds() > 1;
  }
  EXPECT_EQ(num_non_trivial_frames, 5);
}

TEST(ApplyRigConfig, PrefersRefSensorForFramePoses) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  SyntheticDatasetOptions options;
  options.num_rigs = 2;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 5;
  SynthesizeDataset(options, &reconstruction, database.get());

  // Record reference-sensor image poses before conversion. The two images
  // grouped into each new frame have independent (inconsistent) poses, since
  // they come from different trivial rigs.
  NodeHashMap<std::string, Rigid3d> ref_name_to_cam_from_world;
  for (const auto& [_, image] : reconstruction.Images()) {
    if (image.CameraId() == 1) {
      ref_name_to_cam_from_world.emplace(image.Name(), image.CamFromWorld());
    }
  }
  EXPECT_EQ(ref_name_to_cam_from_world.size(), 5);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera000001_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera000002_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 5);

  // Converted frame poses must match the reference-sensor images, not an
  // arbitrary (e.g. last-visited) image in the frame.
  for (const auto& [_, image] : reconstruction.Images()) {
    if (image.CameraId() != 1) {
      continue;
    }
    const Rigid3d& expected = ref_name_to_cam_from_world.at(image.Name());
    EXPECT_THAT(image.CamFromWorld(),
                Rigid3dNear(expected, /*rtol=*/1e-6, /*ttol=*/1e-6));
  }
}

}  // namespace
}  // namespace colmap

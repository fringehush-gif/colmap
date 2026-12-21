// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/rig.h"

#include "colmap/geometry/pose.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/string.h"

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

namespace colmap {
namespace {

using ImagesByName = NodeHashMap<std::string, const Image*>;

const Image* FindImageByName(const ImagesByName& images,
                             const std::string& name) {
  const auto it = images.find(name);
  return it == images.end() ? nullptr : it->second;
}

void CopyCameraIntrinsics(const Camera& src, Camera& dst) {
  dst.model_id = src.model_id;
  dst.params = src.params;
  dst.source = src.source;
}

// Different configured intrinsics cannot both be applied to one camera.
void StageReconstructionCameraOverride(
    camera_t camera_id,
    const Camera& camera,
    FlatHashMap<camera_t, const Camera*>& overrides) {
  const auto [it, inserted] = overrides.try_emplace(camera_id, &camera);
  if (!inserted && it->second != nullptr &&
      (it->second->model_id != camera.model_id ||
       it->second->params != camera.params ||
       it->second->source != camera.source)) {
    it->second = nullptr;
    LOG(WARNING) << "Keeping intrinsics for reconstruction camera " << camera_id
                 << " because its configured overrides disagree";
  }
}

struct CameraUpdate {
  enum class Kind { kExplicitIntrinsics, kInferred, kInferredWithOverride };
  Camera camera;
  Kind kind;
};

// Extract rig and camera calibrations from the given
// reconstruction derived as follows:
//   * Compute the sensor_from_rig poses as the average of the relative
//     poses between registered sensors in the reconstruction.
//   * Set the camera calibration parameters from the first frame with an image
//     of the camera.
void UpdateRigAndCameraCalibsFromReconstruction(
    const Reconstruction& reconstruction,
    const ImagesByName& image_name_to_image,
    const std::map<std::string, std::vector<const Image*>>&
        frame_name_to_images,
    const FlatHashMap<camera_t, const Camera*>& database_overrides,
    Rig& rig,
    std::vector<CameraUpdate>& database_cameras) {
  const auto stage_camera_update = [&](const Image& image,
                                       const Image& calibration) {
    Camera camera = reconstruction.Camera(calibration.CameraId());
    camera.camera_id = image.CameraId();
    const auto override = database_overrides.find(camera.camera_id);
    if (override != database_overrides.end()) {
      CopyCameraIntrinsics(*override->second, camera);
    }
    database_cameras.push_back(
        {std::move(camera),
         override == database_overrides.end()
             ? CameraUpdate::Kind::kInferred
             : CameraUpdate::Kind::kInferredWithOverride});
  };
  NodeHashMap<camera_t,
              std::pair<std::vector<Eigen::Quaterniond>, Eigen::Vector3d>>
      rig_from_cams;
  std::set<camera_t> updated_cameras;
  for (auto& [_, images] : frame_name_to_images) {
    const Image* ref_image = nullptr;
    for (const Image* image : images) {
      if (rig.IsRefSensor(image->DataId().sensor_id)) {
        ref_image = image;
      }
    }

    if (ref_image == nullptr) {
      continue;
    }

    const Image* rig_calib_ref_image =
        FindImageByName(image_name_to_image, ref_image->Name());
    if (rig_calib_ref_image == nullptr || !rig_calib_ref_image->HasPose()) {
      continue;
    }

    const Rigid3d ref_cam_from_world = rig_calib_ref_image->CamFromWorld();
    if (updated_cameras.insert(ref_image->CameraId()).second) {
      stage_camera_update(*ref_image, *rig_calib_ref_image);
    }

    for (const Image* image : images) {
      if (image->CameraId() != ref_image->CameraId()) {
        const Image* rig_calib_image =
            FindImageByName(image_name_to_image, image->Name());
        if (rig_calib_image == nullptr || !rig_calib_image->HasPose()) {
          continue;
        }
        const Rigid3d rig_from_cam =
            ref_cam_from_world * Inverse(rig_calib_image->CamFromWorld());
        auto& [rig_from_cam_rotations, rig_from_cam_translation] =
            rig_from_cams[image->CameraId()];
        if (updated_cameras.insert(image->CameraId()).second) {
          stage_camera_update(*image, *rig_calib_image);
        }
        if (rig_from_cam_rotations.empty()) {
          rig_from_cam_translation = rig_from_cam.translation();
        } else {
          rig_from_cam_translation += rig_from_cam.translation();
        }
        rig_from_cam_rotations.push_back(rig_from_cam.rotation());
      }
    }
  }

  // Compute the average sensor_from_rig poses over all frames.
  for (auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
    if (sensor_from_rig.has_value()) {
      // Do not compute it for explicitly provided poses in the config.
      continue;
    }

    const auto it = rig_from_cams.find(sensor_id.id);
    if (it == rig_from_cams.end()) {
      LOG(WARNING)
          << "Failed to derive sensor_from_rig transformation for camera "
          << sensor_id.id
          << ", because the image was not registered in the given "
             "reconstruction.";
      continue;
    }

    const auto& [rig_from_cam_rotations, rig_from_cam_translation] = it->second;
    const Rigid3d rig_from_cam(
        AverageQuaternions(
            rig_from_cam_rotations,
            std::vector<double>(rig_from_cam_rotations.size(), 1.0)),
        rig_from_cam_translation / rig_from_cam_rotations.size());
    sensor_from_rig = Inverse(rig_from_cam);
  }
}

std::pair<std::vector<Rig>, NodeHashMap<frame_t, Frame>>
ComputeReconstructionRigsAndFrames(const std::vector<Rig>& database_rigs,
                                   const std::vector<Frame>& database_frames,
                                   const std::vector<Image>& database_images,
                                   const Reconstruction& reconstruction,
                                   const ImagesByName& image_name_to_image) {
  FlatHashMap<rig_t, const Rig*> database_rig_ids;
  database_rig_ids.reserve(database_rigs.size());
  for (const Rig& rig : database_rigs) {
    database_rig_ids.emplace(rig.RigId(), &rig);
  }
  FlatHashMap<image_t, const Image*> database_image_ids;
  for (const Image& image : database_images) {
    database_image_ids.emplace(image.ImageId(), &image);
  }

  NodeHashMap<rig_t, Rig> reconstruction_rigs;
  reconstruction_rigs.reserve(database_rigs.size());

  auto visit_frame_data = [&database_image_ids,
                           &image_name_to_image,
                           &database_frames](const auto& visitor) {
    for (const Frame& database_frame : database_frames) {
      for (const data_t& data_id : database_frame.ImageIds()) {
        const Image& database_image = *database_image_ids.at(data_id.id);
        const auto reconstruction_image =
            image_name_to_image.find(database_image.Name());
        if (reconstruction_image == image_name_to_image.end()) {
          continue;
        }
        visitor(database_frame, database_image, *reconstruction_image->second);
      }
    }
  };

  // Update reference sensors in reconstruction rigs.
  // (must be done before updating the non-reference sensors).
  visit_frame_data([&](const Frame& database_frame,
                       const Image& database_image,
                       const Image& reconstruction_image) {
    const Rig& database_rig = *database_rig_ids.at(database_frame.RigId());
    Rig& reconstruction_rig = reconstruction_rigs[database_frame.RigId()];
    reconstruction_rig.SetRigId(database_frame.RigId());

    const sensor_t& database_sensor_id = database_image.DataId().sensor_id;
    const sensor_t& reconstruction_sensor_id =
        reconstruction.Camera(reconstruction_image.CameraId()).SensorId();

    if (!reconstruction_rig.IsRefSensor(reconstruction_sensor_id) &&
        database_rig.IsRefSensor(database_sensor_id)) {
      reconstruction_rig.AddRefSensor(reconstruction_sensor_id);
    }
  });

  NodeHashMap<frame_t, Frame> reconstruction_frames;
  reconstruction_frames.reserve(database_frames.size());
  FlatHashSet<image_t> reconstruction_image_ids;
  visit_frame_data([&](const Frame& database_frame,
                       const Image& database_image,
                       const Image& reconstruction_image) {
    const Rig& database_rig = *database_rig_ids.at(database_frame.RigId());
    const sensor_t& database_sensor_id = database_image.DataId().sensor_id;
    if (database_rig.NonRefSensors().count(database_sensor_id) != 0) {
      Rig& reconstruction_rig = reconstruction_rigs.at(database_frame.RigId());
      const sensor_t reconstruction_sensor_id =
          reconstruction.Camera(reconstruction_image.CameraId()).SensorId();
      if (reconstruction_rig.NonRefSensors().count(reconstruction_sensor_id) ==
          0) {
        reconstruction_rig.AddSensor(
            reconstruction_sensor_id,
            database_rig.SensorFromRig(database_sensor_id));
      }
    }

    THROW_CHECK(
        reconstruction_image_ids.insert(reconstruction_image.ImageId()).second)
        << "Reconstruction image belongs to multiple frames";
    Frame& reconstruction_frame =
        reconstruction_frames[database_frame.FrameId()];
    reconstruction_frame.SetFrameId(database_frame.FrameId());
    reconstruction_frame.SetRigId(database_frame.RigId());
    reconstruction_frame.AddDataId(reconstruction_image.DataId());
    if (reconstruction_image.HasPose()) {
      // Images grouped into one rig frame may have independently estimated,
      // slightly inconsistent poses. The reference sensor directly defines
      // the shared rig pose, so prefer it over poses derived from other sensors
      // using the averaged sensor_from_rig calibration. If the reference image
      // has no pose, keep the first available non-reference pose as a fallback.
      if (database_rig.IsRefSensor(database_sensor_id)) {
        reconstruction_frame.SetRigFromWorld(
            reconstruction_image.CamFromWorld());
      } else if (!reconstruction_frame.HasPose()) {
        reconstruction_frame.SetRigFromWorld(
            Inverse(database_rig.SensorFromRig(database_sensor_id)) *
            reconstruction_image.CamFromWorld());
      }
    }
  });
  THROW_CHECK_EQ(reconstruction_image_ids.size(), reconstruction.NumImages())
      << "Every reconstruction image must have a matching database image";

  std::vector<Rig> rigs;
  rigs.reserve(reconstruction_rigs.size());
  for (auto& [_, rig] : reconstruction_rigs) {
    rigs.push_back(std::move(rig));
  }

  return {std::move(rigs), std::move(reconstruction_frames)};
}

}  // namespace

std::vector<RigConfig> ReadRigConfig(
    const std::filesystem::path& rig_config_path) {
  boost::property_tree::ptree pt;
  boost::property_tree::read_json(rig_config_path.string().c_str(), pt);

  std::vector<RigConfig> configs;
  for (const auto& rig_node : pt) {
    RigConfig& config = configs.emplace_back();
    bool has_ref_sensor = false;
    for (const auto& camera : rig_node.second.get_child("cameras")) {
      RigConfig::RigCamera& config_camera = config.cameras.emplace_back();

      config_camera.image_prefix =
          camera.second.get<std::string>("image_prefix");

      auto cam_from_rig_rotation_node =
          camera.second.get_child_optional("cam_from_rig_rotation");
      auto cam_from_rig_translation_node =
          camera.second.get_child_optional("cam_from_rig_translation");
      if (cam_from_rig_rotation_node && cam_from_rig_translation_node) {
        Rigid3d cam_from_rig;

        int index = 0;
        Eigen::Vector4d cam_from_rig_wxyz;
        for (const auto& node : cam_from_rig_rotation_node.get()) {
          // Note: get_value<double>() is locale-dependent, so parse the raw
          // token with the locale-independent StringToDouble instead.
          cam_from_rig_wxyz[index++] =
              StringToDouble(node.second.get_value<std::string>());
        }
        cam_from_rig.rotation() = Eigen::Quaterniond(cam_from_rig_wxyz(0),
                                                     cam_from_rig_wxyz(1),
                                                     cam_from_rig_wxyz(2),
                                                     cam_from_rig_wxyz(3));

        THROW_CHECK(cam_from_rig_translation_node);
        index = 0;
        for (const auto& node : cam_from_rig_translation_node.get()) {
          cam_from_rig.translation()(index++) =
              StringToDouble(node.second.get_value<std::string>());
        }
        config_camera.cam_from_rig = cam_from_rig;
      }

      auto ref_sensor_node = camera.second.get_child_optional("ref_sensor");
      if (ref_sensor_node && ref_sensor_node.get().get_value<bool>()) {
        THROW_CHECK(!cam_from_rig_rotation_node &&
                    !cam_from_rig_translation_node)
            << "Reference sensor must not have cam_from_rig";
        THROW_CHECK(!has_ref_sensor)
            << "Rig must only have one reference sensor";
        config_camera.ref_sensor = true;
        has_ref_sensor = true;
      }

      auto camera_model_name_node =
          camera.second.get_child_optional("camera_model_name");
      auto camera_params_node =
          camera.second.get_child_optional("camera_params");
      if (camera_model_name_node && camera_params_node) {
        config_camera.camera = std::make_optional<Camera>();
        config_camera.camera->model_id = CameraModelNameToId(
            camera.second.get<std::string>("camera_model_name"));
        config_camera.camera->source = CameraSource::USER;
        for (const auto& node : camera_params_node.get()) {
          config_camera.camera->params.push_back(
              StringToDouble(node.second.get_value<std::string>()));
        }
      }
    }

    THROW_CHECK(has_ref_sensor) << "Rig must have one reference sensor";
  }

  return configs;
}

void ApplyRigConfig(const std::vector<RigConfig>& configs,
                    Database& database,
                    Reconstruction* reconstruction) {
  const std::vector<Image> images = database.ReadAllImages();
  ImagesByName image_name_to_image;
  if (reconstruction != nullptr) {
    image_name_to_image.reserve(reconstruction->NumImages());
    for (const auto& [_, image] : reconstruction->Images()) {
      image_name_to_image.emplace(image.Name(), &image);
    }
  }

  std::set<image_t> configured_image_ids;
  // Use vector indices until the database assigns persistent rig/frame IDs.
  std::vector<Rig> rigs;
  std::vector<Frame> frames;
  std::vector<CameraUpdate> database_cameras;
  FlatHashMap<std::pair<camera_t, camera_t>, const Camera*, PairHash>
      reconstruction_override_targets;

  for (const RigConfig& config : configs) {
    Rig rig;
    rig.SetRigId(rigs.size());
    FlatHashMap<camera_t, const Camera*> config_overrides;

    const size_t num_cameras = config.cameras.size();

    std::vector<std::optional<camera_t>> camera_ids(num_cameras);
    std::map<std::string, std::vector<const Image*>> frame_name_to_images;
    for (const Image& image : images) {
      for (size_t camera_idx = 0; camera_idx < num_cameras; ++camera_idx) {
        const auto& config_camera = config.cameras[camera_idx];
        if (StringStartsWith(image.Name(), config_camera.image_prefix)) {
          const std::string frame_name =
              StringGetAfter(image.Name(), config_camera.image_prefix);
          frame_name_to_images[frame_name].push_back(&image);
          std::optional<camera_t>& camera_id = camera_ids[camera_idx];
          if (camera_id.has_value()) {
            THROW_CHECK_EQ(*camera_id, image.CameraId())
                << "Inconsistent cameras for images with prefix: "
                << config_camera.image_prefix
                << ". Consider setting --ImageReader.camera_mode PER_FOLDER "
                   "during feature extraction or manually assign consistent "
                   "camera_id's.";
          } else {
            camera_id = image.CameraId();
            if (config_camera.camera.has_value()) {
              config_overrides[image.CameraId()] = &*config_camera.camera;
              Camera database_camera = *config_camera.camera;
              database_camera.camera_id = image.CameraId();
              database_cameras.push_back(
                  {std::move(database_camera),
                   CameraUpdate::Kind::kExplicitIntrinsics});
            }
          }
          if (reconstruction != nullptr && config_camera.camera.has_value()) {
            const Image* reconstruction_image =
                FindImageByName(image_name_to_image, image.Name());
            if (reconstruction_image != nullptr) {
              const auto target = std::make_pair(
                  image.CameraId(), reconstruction_image->CameraId());
              reconstruction_override_targets[target] = &*config_camera.camera;
            }
          }
        }
      }
    }

    // Sensors are identified by their camera, so images of different sensors
    // must not share a camera. Otherwise, their images would all be assigned
    // to the same sensor in the frames below.
    std::map<camera_t, size_t> camera_id_to_idx;
    for (size_t camera_idx = 0; camera_idx < num_cameras; ++camera_idx) {
      const auto& config_camera = config.cameras[camera_idx];
      const std::optional<camera_t>& camera_id = camera_ids[camera_idx];
      THROW_CHECK(camera_id.has_value())
          << "At least one image must exist for each camera in the rig";
      const auto [it, inserted] =
          camera_id_to_idx.emplace(*camera_id, camera_idx);
      THROW_CHECK(inserted)
          << "Images with prefixes " << config.cameras[it->second].image_prefix
          << " and " << config_camera.image_prefix << " share camera "
          << *camera_id
          << ". Consider setting --ImageReader.camera_mode PER_FOLDER "
             "during feature extraction or manually assign distinct "
             "camera_id's.";
      if (config_camera.ref_sensor) {
        rig.AddRefSensor(sensor_t(SensorType::CAMERA, *camera_id));
      } else {
        rig.AddSensor(sensor_t(SensorType::CAMERA, *camera_id),
                      config_camera.cam_from_rig);
      }
    }

    THROW_CHECK_GT(rig.NumSensors(), 0) << "Rig must have at least one sensor";

    for (auto& [frame_name, images] : frame_name_to_images) {
      Frame frame;
      frame.SetRigId(rig.RigId());
      for (const Image* image : images) {
        const data_t& data_id = image->DataId();
        THROW_CHECK(rig.HasSensor(data_id.sensor_id))
            << rig << " must not contain Image(image_id=" << image->ImageId()
            << ", camera_id=" << image->CameraId() << ", name=" << image->Name()
            << ")";
        frame.AddDataId(data_id);
        THROW_CHECK(configured_image_ids.insert(image->ImageId()).second)
            << "Image belongs to multiple rig configurations: "
            << image->Name();
      }
      frame.SetFrameId(frames.size());
      frames.push_back(std::move(frame));
    }

    if (reconstruction != nullptr) {
      UpdateRigAndCameraCalibsFromReconstruction(*reconstruction,
                                                 image_name_to_image,
                                                 frame_name_to_images,
                                                 config_overrides,
                                                 rig,
                                                 database_cameras);
    }
    rigs.push_back(std::move(rig));
  }

  // Create trivial rigs/frames for images without configuration.
  // This is necessary because we replace all rigs/frames below.
  NodeHashMap<camera_t, rig_t> camera_to_rig_id;
  for (const Image& image : images) {
    if (configured_image_ids.count(image.ImageId()) > 0) {
      continue;
    }
    const sensor_t sensor_id(SensorType::CAMERA, image.CameraId());
    auto rig_id_it = camera_to_rig_id.find(image.CameraId());
    if (rig_id_it == camera_to_rig_id.end()) {
      Rig rig;
      rig.SetRigId(rigs.size());
      rig.AddRefSensor(sensor_id);
      rig_id_it = camera_to_rig_id.emplace(image.CameraId(), rig.RigId()).first;
      rigs.push_back(std::move(rig));
    }
    Frame frame;
    frame.SetRigId(rig_id_it->second);
    frame.AddDataId(data_t(sensor_id, image.ImageId()));
    frame.SetFrameId(frames.size());
    frames.push_back(std::move(frame));
  }

  FlatHashSet<sensor_t> ref_sensor_ids;
  FlatHashSet<sensor_t> non_ref_sensor_ids;
  for (const Rig& rig : rigs) {
    THROW_CHECK(ref_sensor_ids.insert(rig.RefSensorId()).second)
        << "Reference sensor belongs to multiple rigs";
    for (const auto& [sensor_id, _] : rig.NonRefSensors()) {
      THROW_CHECK(non_ref_sensor_ids.insert(sensor_id).second)
          << "Non-reference sensor belongs to multiple rigs";
    }
  }
  for (const CameraUpdate& update : database_cameras) {
    THROW_CHECK(database.ExistsCamera(update.camera.camera_id))
        << "Cannot update a camera absent from the database";
    THROW_CHECK(update.camera.VerifyParams()) << "Invalid camera parameters";
    THROW_CHECK_NE(update.camera.source, CameraSource::BEST)
        << "Camera source cannot be BEST when updating database.";
  }
  FlatHashMap<camera_t, const Camera*> reconstruction_overrides;
  if (reconstruction != nullptr) {
    // Keep each explicit override with its matched reconstruction camera.
    for (const auto& [target, camera] : reconstruction_override_targets) {
      StageReconstructionCameraOverride(
          target.second, *camera, reconstruction_overrides);
    }

    // Validate the grouping before changing the database.
    ComputeReconstructionRigsAndFrames(
        rigs, frames, images, *reconstruction, image_name_to_image);
  }

  database.ClearFrames();
  database.ClearRigs();
  for (Rig& rig : rigs) {
    rig.SetRigId(database.WriteRig(rig));
    LOG(INFO) << "Configured: " << rig;
  }
  for (Frame& frame : frames) {
    frame.SetRigId(rigs.at(frame.RigId()).RigId());
    frame.SetFrameId(database.WriteFrame(frame));
    LOG(INFO) << "Configured: " << frame;
  }
  FlatHashSet<std::pair<camera_t, CameraSource>, PairHash>
      explicit_database_rows;
  for (const CameraUpdate& update : database_cameras) {
    if (update.kind == CameraUpdate::Kind::kExplicitIntrinsics) {
      // Earlier calibration updates may have changed the camera dimensions.
      Camera camera = database.ReadCamera(update.camera.camera_id);
      const CameraSource source = update.camera.source == CameraSource::UNKNOWN
                                      ? camera.source
                                      : update.camera.source;
      CopyCameraIntrinsics(update.camera, camera);
      database.UpdateCamera(camera);
      explicit_database_rows.emplace(camera.camera_id, source);
    } else {
      if (update.kind == CameraUpdate::Kind::kInferred &&
          !explicit_database_rows.empty()) {
        const CameraSource source =
            update.camera.source == CameraSource::UNKNOWN
                ? database.ReadCamera(update.camera.camera_id).source
                : update.camera.source;
        // Preserve a prior configuration's explicit row, not other sources.
        if (explicit_database_rows.contains(
                {update.camera.camera_id, source})) {
          continue;
        }
      }
      database.UpdateCamera(update.camera);
    }
  }
  if (reconstruction != nullptr) {
    for (const auto& [camera_id, camera] : reconstruction_overrides) {
      if (camera != nullptr) {
        CopyCameraIntrinsics(*camera, reconstruction->Camera(camera_id));
      }
    }
    // Reuse the validated order with the IDs assigned by the database.
    auto [new_rigs, new_frames] = ComputeReconstructionRigsAndFrames(
        rigs, frames, images, *reconstruction, image_name_to_image);
    std::vector<Frame> ordered_frames;
    ordered_frames.reserve(new_frames.size());
    for (auto& [_, frame] : new_frames) {
      ordered_frames.push_back(std::move(frame));
    }
    reconstruction->SetRigsAndFrames(std::move(new_rigs),
                                     std::move(ordered_frames));
  }
}

}  // namespace colmap

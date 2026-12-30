// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/mvs/fusion.h"

#include "colmap/math/math.h"
#include "colmap/util/cache.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/endian.h"
#include "colmap/util/file.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/misc.h"
#include "colmap/util/threading.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <type_traits>

#include <Eigen/Geometry>

#ifdef COLMAP_FUSION_ZSTD_ENABLED
#include <zstd.h>
#endif

namespace colmap {
namespace mvs {
namespace internal {

// Use the sparse model to find most connected image that has not yet been
// fused. This is used as a heuristic to ensure that the workspace cache reuses
// already cached images as efficient as possible.
int FindNextImage(const std::vector<std::vector<int>>& overlapping_images,
                  const std::vector<char>& used_images,
                  const std::vector<char>& fused_images,
                  const int prev_image_idx) {
  THROW_CHECK_EQ(used_images.size(), fused_images.size());

  for (const auto image_idx : overlapping_images.at(prev_image_idx)) {
    if (used_images.at(image_idx) && !fused_images.at(image_idx)) {
      return image_idx;
    }
  }

  // If none of the overlapping images are not yet fused, simply return the
  // first image that has not yet been fused.
  for (size_t image_idx = 0; image_idx < fused_images.size(); ++image_idx) {
    if (used_images[image_idx] && !fused_images[image_idx]) {
      return image_idx;
    }
  }

  return -1;
}

}  // namespace internal

namespace {

// Fuse rejects depth <= 0 before looking at the normal or color. For heavily
// filtered, aligned grids, keep the exact samples it can reach. Each block
// indexes 32 consecutive pixels into the dense list of surviving samples.
struct PackedImage {
  struct Block {
    uint32_t offset;
    uint32_t bits;

    bool Lookup(size_t pixel, size_t& index) const {
      const uint32_t bit = uint32_t{1} << (pixel % 32);
      if (!(bits & bit)) return false;
      index = offset + std::bitset<32>(bits & (bit - 1)).count();
      return true;
    }
  };
  struct Sample {
    float depth;
    float normal[3];
  };
  std::vector<Block> blocks;
  std::vector<Sample> samples;
  // Keep the three RGB bytes separate to avoid padding each sample.
  std::vector<BitmapColor<uint8_t>> colors;

  static bool Aligned(const DepthMap& depth,
                      const NormalMap& normal,
                      const Bitmap& rgb) {
    const size_t w = depth.GetWidth();
    const size_t h = depth.GetHeight();
    const auto& d = depth.GetData();
    // Unit bitmap scale and exact integer coordinates for nearest sampling.
    if (!rgb.IsRGB() || depth.GetDepth() != 1 || normal.GetDepth() != 3 ||
        w != normal.GetWidth() || h != normal.GetHeight() ||
        w != static_cast<size_t>(rgb.Width()) ||
        h != static_cast<size_t>(rgb.Height()) || w > (1u << 24) ||
        h > (1u << 24) || d.size() > UINT32_MAX) {
      return false;
    }
    return !d.empty() && w * h == d.size() &&
           normal.GetData().size() == 3 * d.size() &&
           rgb.RowMajorData().size() == 3 * d.size();
  }

  bool Pack(const DepthMap& depth, const NormalMap& normal, const Bitmap& rgb) {
    if (!Aligned(depth, normal, rgb)) return false;
    const auto& d = depth.GetData();
    // Match the rejection predicate exactly, including for NaN.
    const size_t count =
        std::count_if(d.begin(), d.end(), [](float z) { return !(z <= 0.0f); });
    // Require at least a quarter of the pixels to be empty since conversion
    // temporarily holds both layouts.
    if (count > d.size() * uint64_t{3} / 4) {
      return false;
    }

    samples.reserve(count);
    colors.reserve(count);
    PackRegion(depth, normal, rgb, 0, 0, depth.GetWidth(), depth.GetHeight());
    return true;
  }

  void PackRegion(const DepthMap& depth,
                  const NormalMap& normal,
                  const Bitmap& rgb,
                  size_t x,
                  size_t y,
                  size_t width,
                  size_t height) {
    samples.clear();
    colors.clear();
    blocks.clear();
    blocks.reserve((width * height + 31) / 32);
    const auto& d = depth.GetData();
    const auto& n = normal.GetData();
    const auto& pixels = rgb.RowMajorData();
    for (size_t row = 0; row < height; ++row) {
      for (size_t col = 0; col < width; ++col) {
        const size_t i = (row + y) * depth.GetWidth() + x + col;
        const size_t bit = (row * width + col) % 32;
        if (bit == 0) {
          blocks.push_back({static_cast<uint32_t>(samples.size()), 0});
        }
        if (d[i] <= 0.0f) {
          continue;
        }
        blocks.back().bits |= uint32_t{1} << bit;
        samples.push_back({d[i], {n[i], n[i + d.size()], n[i + 2 * d.size()]}});
        colors.push_back({pixels[3 * i], pixels[3 * i + 1], pixels[3 * i + 2]});
      }
    }
  }

  const Sample* Get(size_t i) const {
    size_t index;
    return blocks[i / 32].Lookup(i, index) ? &samples.at(index) : nullptr;
  }

  BitmapColor<uint8_t> Color(const Sample* sample) const {
    return colors[sample - samples.data()];
  }
};

// A tile stays pinned while a row task reads its sample and color. The local
// slots are indexed by image because adjacent projections often revisit it.
class FusionTileCache {
  static constexpr size_t kShards = 32;
  static constexpr size_t MaxTileBytes(size_t edge) {
    return edge * edge *
               (sizeof(PackedImage::Sample) + sizeof(BitmapColor<uint8_t>)) +
           edge * edge / 32 * sizeof(PackedImage::Block);
  }

  struct Entry {
    std::streamoff offset = 0;
    // A tile spans at most 64 x 64 pixels.
    uint16_t samples = 0;
    uint16_t blocks = 0;
    uint32_t stored = 0;

    size_t Bytes() const {
      return blocks * sizeof(PackedImage::Block) +
             samples *
                 (sizeof(PackedImage::Sample) + sizeof(BitmapColor<uint8_t>));
    }
  };
  struct Grid {
    size_t width = 0;
    std::vector<Entry> entries;
  };
  // Keep the scratch layout in one allocation. Copy only the requested
  // values into live objects without assuming byte array alignment.
  struct Tile {
    Entry entry;
    size_t capacity;
    std::unique_ptr<char[]> data;

    size_t NumBytes() const { return capacity; }

    const char* Get(size_t pixel, PackedImage::Sample& sample) const {
      PackedImage::Block block;
      THROW_CHECK_LT(pixel / 32, entry.blocks);
      std::memcpy(
          &block, data.get() + pixel / 32 * sizeof(block), sizeof(block));
      size_t index;
      if (!block.Lookup(pixel, index)) return nullptr;
      THROW_CHECK_LT(index, entry.samples);
      const char* samples = data.get() + entry.blocks * sizeof(block);
      std::memcpy(&sample, samples + index * sizeof(sample), sizeof(sample));
      return samples + entry.samples * sizeof(sample) +
             index * sizeof(BitmapColor<uint8_t>);
    }
  };
  using Cache = MemoryConstrainedLRUCache<size_t, Tile>;
  struct Shard {
    std::mutex mutex;
    std::unique_ptr<Cache> cache;
#ifdef COLMAP_FUSION_ZSTD_ENABLED
    std::vector<char> frame;
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> decoder{
        ZSTD_createDCtx(), &ZSTD_freeDCtx};
#endif
  };

 public:
  struct Slot {
    size_t key = 0;
    std::shared_ptr<const Tile> tile;
  };

  FusionTileCache(std::iostream& scratch,
                  size_t images,
                  size_t requested_images,
                  size_t workers,
                  double cache_size,
                  const StereoFusion::TileReader& read_at)
      : scratch_(scratch), read_at_(read_at), grids_(images) {
    THROW_CHECK(scratch.seekp(0, std::ios::end));
    THROW_CHECK(scratch.tellp() == std::streampos(0));
    const double bytes = cache_size * (size_t{1} << 30);
    THROW_CHECK(bytes > 0 && bytes < std::numeric_limits<size_t>::max());
    const size_t budget = static_cast<size_t>(bytes);
    static_assert(MaxTileBytes(64) <= kBufferBytes);
    THROW_CHECK_GT(workers, 0);
    // Prefer larger reads when reachable worker pins and one tile per
    // shard fit in half the budget. Otherwise leave more room for reuse.
    const size_t full_slots = std::min<size_t>(images, 256);
    const size_t possible_pins = std::min(full_slots, requested_images);
    const size_t half_tiles = budget / 2 / MaxTileBytes(64);
    if (half_tiles >= kShards &&
        (half_tiles - kShards) / workers > possible_pins) {
      edge_ = 64;
    }
    // Allow each worker to keep evicted tiles alive and load one more.
    const size_t tiles = budget / MaxTileBytes(edge_);
    THROW_CHECK_GE(tiles, kShards);
    const size_t per_worker = (tiles - kShards) / workers;
    THROW_CHECK_GE(per_worker, 2);
    slots_ = std::min(full_slots, per_worker - 1);
    // Only requested images can pin tiles. Keep the lookup table wide
    // to reduce collisions between sparse image indices.
    const size_t pins = std::min(slots_, requested_images);
    const size_t reserved = workers * (pins + 1) * MaxTileBytes(edge_);
    for (auto& shard : shards_) {
      shard.cache =
          std::make_unique<Cache>((budget - reserved) / kShards,
                                  [this](size_t key) { return Read(key); });
    }
  }

  void Stage(size_t i,
             const DepthMap& depth,
             const NormalMap& normal,
             const Bitmap& rgb) {
    THROW_CHECK(PackedImage::Aligned(depth, normal, rgb));
    THROW_CHECK_LE(((depth.GetWidth() + edge_ - 1) / edge_) *
                       ((depth.GetHeight() + edge_ - 1) / edge_),
                   std::numeric_limits<size_t>::max() / grids_.size());
    Grid& grid = grids_.at(i);
    grid.width = depth.GetWidth();
    PackedImage tile;
#ifdef COLMAP_FUSION_ZSTD_ENABLED
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> encoder(
        ZSTD_createCCtx(), &ZSTD_freeCCtx);
    THROW_CHECK(encoder != nullptr);
    std::vector<char> raw(MaxTileBytes(edge_));
    std::vector<char> frame(ZSTD_compressBound(raw.size()));
#endif
    for (size_t y = 0; y < depth.GetHeight(); y += edge_) {
      for (size_t x = 0; x < grid.width; x += edge_) {
        tile.PackRegion(depth,
                        normal,
                        rgb,
                        x,
                        y,
                        std::min(edge_, grid.width - x),
                        std::min(edge_, depth.GetHeight() - y));
        Entry& entry = grid.entries.emplace_back();
        if (tile.samples.empty()) continue;
        THROW_CHECK_LE(tile.samples.size(), 4096u);
        THROW_CHECK_LE(tile.blocks.size(), 128u);
        entry.samples = static_cast<uint16_t>(tile.samples.size());
        entry.blocks = static_cast<uint16_t>(tile.blocks.size());
        const size_t bytes = entry.Bytes();
        entry.stored = static_cast<uint32_t>(bytes);
#ifdef COLMAP_FUSION_ZSTD_ENABLED
        // Pack and compress before taking the shared stream lock.
        size_t pos = 0;
        Append(raw.data(), pos, tile.blocks);
        Append(raw.data(), pos, tile.samples);
        Append(raw.data(), pos, tile.colors);
        THROW_CHECK_EQ(pos, bytes);
        const size_t len = ZSTD_compressCCtx(
            encoder.get(), frame.data(), frame.size(), raw.data(), bytes, -3);
        THROW_CHECK(!ZSTD_isError(len));
        if (len < bytes) entry.stored = static_cast<uint32_t>(len);
#endif
        std::lock_guard<std::mutex> lock(io_mutex_);
        if (entry.stored > buffer_.size() - pending_) Drain();
        THROW_CHECK_LE(next_offset_,
                       std::numeric_limits<std::streamoff>::max() -
                           static_cast<std::streamoff>(entry.stored));
        entry.offset = next_offset_;
        next_offset_ += entry.stored;
#ifdef COLMAP_FUSION_ZSTD_ENABLED
        const char* payload = len < bytes ? frame.data() : raw.data();
        std::memcpy(buffer_.data() + pending_, payload, entry.stored);
        pending_ += entry.stored;
#else
        Append(buffer_.data(), pending_, tile.blocks);
        Append(buffer_.data(), pending_, tile.samples);
        Append(buffer_.data(), pending_, tile.colors);
#endif
      }
    }
  }

  // LoadEager has joined all staging tasks.
  void FinishStaging() {
    Drain();
    THROW_CHECK(scratch_.flush());
  }

  bool Ready(size_t i) const { return !grids_.at(i).entries.empty(); }

  const Tile* Get(size_t i,
                  size_t row,
                  size_t col,
                  std::vector<Slot>& local,
                  size_t& pixel) {
    return edge_ == 64 ? GetTile<64>(i, row, col, local, pixel)
                       : GetTile<32>(i, row, col, local, pixel);
  }

  // Called only after joining all row tasks for the current image.
  void Retire(size_t i) {
    auto& grid = grids_[i];
    for (size_t j = 0; j < grid.entries.size(); ++j) {
      const size_t key = j * grids_.size() + i;
      GetShard(key).cache->Evict(key);
    }
    grid = {};
  }

 private:
  template <size_t kEdge>
  const Tile* GetTile(size_t i,
                      size_t row,
                      size_t col,
                      std::vector<Slot>& local,
                      size_t& pixel) {
    const Grid& grid = grids_[i];
    const size_t index =
        row / kEdge * ((grid.width + kEdge - 1) / kEdge) + col / kEdge;
    if (grid.entries.at(index).samples == 0) return nullptr;
    const size_t key = index * grids_.size() + i;
    if (local.empty()) local.resize(slots_);
    Slot& slot = local[i % slots_];
    if (!slot.tile || slot.key != key) {
      slot.tile.reset();
      auto& shard = GetShard(key);
      std::lock_guard<std::mutex> lock(shard.mutex);
      slot.tile = shard.cache->Get(key);
      slot.key = key;
    }
    const size_t width = std::min(kEdge, grid.width - col / kEdge * kEdge);
    pixel = row % kEdge * width + col % kEdge;
    return slot.tile.get();
  }

  Shard& GetShard(size_t key) {
    // Mix both the image and tile indices, even for power-of-two image counts.
    return shards_[((key * uint64_t{11400714819323198485ull}) >> 32) % kShards];
  }

  void Drain() {
    if (pending_ == 0) return;
    THROW_CHECK(scratch_.write(buffer_.data(), pending_));
    pending_ = 0;
  }

  template <typename T>
  static void Append(char* data, size_t& pos, const std::vector<T>& values) {
    static_assert(std::is_trivially_copyable_v<T>);
    const size_t bytes = values.size() * sizeof(T);
    std::memcpy(data + pos, values.data(), bytes);
    pos += bytes;
  }

  std::shared_ptr<Tile> Read(size_t key) {
    const Entry& entry =
        grids_[key % grids_.size()].entries[key / grids_.size()];
    const size_t bytes = entry.Bytes();
    THROW_CHECK_LE(bytes, MaxTileBytes(edge_));
    auto tile = std::make_shared<Tile>();
    tile->entry = entry;
    // Reuse allocation sizes across tiles with different sample counts.
    // Charge the full allocation, but read only the packed bytes.
    constexpr size_t kStep = 1024;
    tile->capacity = std::min(MaxTileBytes(edge_),
                              (bytes + kStep - 1) / kStep * kStep);
    tile->data.reset(new char[tile->capacity]);
    auto read = [&](char* dst) {
      if (read_at_) {
        THROW_CHECK_EQ(read_at_(entry.offset, entry.stored, dst), entry.stored);
        return;
      }
      std::lock_guard<std::mutex> lock(io_mutex_);
      THROW_CHECK(scratch_.seekg(entry.offset, std::ios::beg));
      THROW_CHECK(scratch_.read(dst, entry.stored));
    };
#ifdef COLMAP_FUSION_ZSTD_ENABLED
    if (entry.stored < bytes) {
      // The caller holds this shard's lock throughout the cache miss.
      auto& shard = GetShard(key);
      THROW_CHECK(shard.decoder != nullptr);
      if (shard.frame.empty()) shard.frame.resize(MaxTileBytes(edge_));
      read(shard.frame.data());
      const size_t len = ZSTD_decompressDCtx(shard.decoder.get(),
                                              tile->data.get(),
                                              bytes,
                                              shard.frame.data(),
                                              entry.stored);
      THROW_CHECK(!ZSTD_isError(len));
      THROW_CHECK_EQ(len, bytes);
      return tile;
    }
#endif
    THROW_CHECK_EQ(entry.stored, bytes);
    read(tile->data.get());
    return tile;
  }

  static constexpr size_t kBufferBytes = 1 << 20;
  size_t edge_ = 32;
  std::array<char, kBufferBytes> buffer_;
  std::streamoff next_offset_ = 0;
  size_t pending_ = 0;
  std::iostream& scratch_;
  const StereoFusion::TileReader& read_at_;
  std::mutex io_mutex_;
  std::vector<Grid> grids_;
  std::array<Shard, kShards> shards_;
  size_t slots_;
};

}  // namespace

// Scratch belongs to one row task and retains capacity only within that task.
struct StereoFusion::FusionBuffers {
  const PackedImage* packed = nullptr;
  FusionTileCache* cache = nullptr;
  std::vector<FusionTileCache::Slot> local;
  void Clear() {
    fusion_queue.clear();
    fused_point_x.clear();
    fused_point_y.clear();
    fused_point_z.clear();
    fused_point_nx.clear();
    fused_point_ny.clear();
    fused_point_nz.clear();
    fused_point_r.clear();
    fused_point_g.clear();
    fused_point_b.clear();
  }

  std::vector<FusionData> fusion_queue;
  std::vector<float> fused_point_x;
  std::vector<float> fused_point_y;
  std::vector<float> fused_point_z;
  std::vector<float> fused_point_nx;
  std::vector<float> fused_point_ny;
  std::vector<float> fused_point_nz;
  std::vector<uint8_t> fused_point_r;
  std::vector<uint8_t> fused_point_g;
  std::vector<uint8_t> fused_point_b;
};

void StereoFusionOptions::Print() const {
#define PrintOption(option) LOG(INFO) << #option ": " << (option);
  LOG_HEADING2("StereoFusion::Options");
  PrintOption(mask_path);
  PrintOption(max_image_size);
  PrintOption(min_num_pixels);
  PrintOption(max_num_pixels);
  PrintOption(max_traversal_depth);
  PrintOption(max_reproj_error);
  PrintOption(max_depth_error);
  PrintOption(max_normal_error);
  PrintOption(check_num_images);
  PrintOption(use_cache);
  PrintOption(cache_size);
  const auto& bbox_min = bounding_box.first.transpose().eval();
  const auto& bbox_max = bounding_box.second.transpose().eval();
  PrintOption(bbox_min);
  PrintOption(bbox_max);
#undef PrintOption
}

bool StereoFusionOptions::Check() const {
  CHECK_OPTION_IN(min_num_pixels, 1, max_num_pixels);
  CHECK_OPTION_GT(max_traversal_depth, 0);
  CHECK_OPTION_GE(max_reproj_error, 0);
  CHECK_OPTION_GE(max_depth_error, 0);
  CHECK_OPTION_GE(max_normal_error, 0);
  CHECK_OPTION_GT(check_num_images, 0);
  CHECK_OPTION_GT(cache_size, 0);
  return true;
}

StereoFusion::StereoFusion(const StereoFusionOptions& options,
                           const std::filesystem::path& workspace_path,
                           const std::string& workspace_format,
                           const std::string& pmvs_option_name,
                           const std::string& input_type)
    : options_(options),
      workspace_path_(workspace_path),
      workspace_format_(workspace_format),
      pmvs_option_name_(pmvs_option_name),
      input_type_(input_type),
      max_squared_reproj_error_(options_.max_reproj_error *
                                options_.max_reproj_error),
      min_cos_normal_error_(std::cos(DegToRad(options_.max_normal_error))) {
  THROW_CHECK(options_.Check());
}

const std::vector<PlyPoint>& StereoFusion::GetFusedPoints() const {
  return fused_points_;
}

const std::vector<std::vector<int>>& StereoFusion::GetFusedPointsVisibility()
    const {
  return fused_points_visibility_;
}

void StereoFusion::Run() { RunImpl(nullptr, {}); }

void StereoFusion::RunWithTileCache(std::iostream& scratch) {
  RunWithTileReader(scratch, {});
}

void StereoFusion::RunWithTileReader(std::iostream& scratch,
                                     const TileReader& read_at) {
  THROW_CHECK(!options_.use_cache);
  RunImpl(&scratch, read_at);
}

void StereoFusion::RunImpl(std::iostream* scratch, const TileReader& read_at) {
  task_fused_points_.clear();
  task_fused_points_visibility_.clear();
  fused_pixel_masks_.clear();
  Timer run_timer;
  run_timer.Start();

  fused_points_.clear();
  fused_points_visibility_.clear();

  options_.Print();

  LOG(INFO) << "Reading workspace...";

  Workspace::Options workspace_options;

  auto workspace_format_lower_case = workspace_format_;
  StringToLower(&workspace_format_lower_case);
  if (workspace_format_lower_case == "pmvs") {
    workspace_options.stereo_folder =
        StringPrintf("stereo-%s", pmvs_option_name_.c_str());
  }

  workspace_options.num_threads = options_.num_threads;
  workspace_options.max_image_size = options_.max_image_size;
  workspace_options.image_as_rgb = true;
  workspace_options.cache_size = options_.cache_size;
  workspace_options.workspace_path = workspace_path_;
  workspace_options.workspace_format = workspace_format_;
  workspace_options.input_type = input_type_;

  const auto image_names = ReadTextFileLines(
      workspace_path_ / workspace_options.stereo_folder / "fusion.cfg");
  std::unique_ptr<FusionTileCache> cache;
  std::vector<PackedImage> packed;
  int num_threads = 1;
  if (options_.use_cache) {
    workspace_ = std::make_unique<CachedWorkspace>(workspace_options);
  } else {
    num_threads = GetEffectiveNumThreads(options_.num_threads);
    // Staging holds full image inputs until they reach one shared stream.
    if (scratch) {
      workspace_options.num_threads = std::min(num_threads, 4);
    }
    workspace_ = std::make_unique<Workspace>(workspace_options);
    if (scratch) {
      const auto& images = workspace_->GetModel().images;
      cache = std::make_unique<FusionTileCache>(*scratch,
                                                images.size(),
                                                image_names.size(),
                                                num_threads,
                                                options_.cache_size,
                                                read_at);
      workspace_->LoadEager(image_names, [&](int i) {
        const auto& depth = workspace_->GetDepthMap(i);
        THROW_CHECK_EQ(depth.GetWidth(), images.at(i).GetWidth());
        THROW_CHECK_EQ(depth.GetHeight(), images.at(i).GetHeight());
        cache->Stage(
            i, depth, workspace_->GetNormalMap(i), workspace_->GetBitmap(i));
        workspace_->ReleaseEagerImageInputs(i);
      });
      cache->FinishStaging();
    } else if (image_names.size() / 2 < static_cast<size_t>(num_threads)) {
      // Packing briefly holds both layouts. Skip it for a single loader batch.
      workspace_->Load(image_names);
    } else {
      packed.resize(workspace_->GetModel().images.size());
      workspace_->LoadEager(image_names, [&](int i) {
        if (packed[i].Pack(workspace_->GetDepthMap(i),
                           workspace_->GetNormalMap(i),
                           workspace_->GetBitmap(i))) {
          workspace_->ReleaseEagerImageInputs(i);
        }
      });
    }
  }

  if (CheckIfStopped()) {
    workspace_.reset();
    run_timer.PrintMinutes();
    return;
  }

  LOG(INFO) << "Reading configuration...";

  const auto& model = workspace_->GetModel();

  const double kMinTriangulationAngle = 0;
  if (model.GetMaxOverlappingImagesFromPMVS().empty()) {
    overlapping_images_ = model.GetMaxOverlappingImages(
        options_.check_num_images, kMinTriangulationAngle);
  } else {
    overlapping_images_ = model.GetMaxOverlappingImagesFromPMVS();
  }

  task_fused_points_.resize(num_threads);
  task_fused_points_visibility_.resize(num_threads);

  used_images_.assign(model.images.size(), false);
  fused_images_.assign(model.images.size(), false);
  fused_pixel_masks_.resize(model.images.size());
  depth_map_sizes_.resize(model.images.size());
  bitmap_scales_.resize(model.images.size());
  P_.resize(model.images.size());
  inv_P_.resize(model.images.size());
  inv_R_.resize(model.images.size());

  for (const auto& image_name : image_names) {
    const int image_idx = model.GetImageIdx(image_name);

    if (!workspace_->HasBitmap(image_idx) ||
        !workspace_->HasDepthMap(image_idx) ||
        !workspace_->HasNormalMap(image_idx)) {
      LOG(WARNING) << StringPrintf(
          "Ignoring image %s, because input does not exist.",
          image_name.c_str());
      continue;
    }

    const auto& image = model.images.at(image_idx);
    if (cache) THROW_CHECK(cache->Ready(image_idx));
    const bool is_packed =
        cache || (!packed.empty() && !packed[image_idx].blocks.empty());
    const auto* depth_map =
        is_packed ? nullptr : &workspace_->GetDepthMap(image_idx);
    const size_t width = is_packed ? image.GetWidth() : depth_map->GetWidth();
    const size_t height =
        is_packed ? image.GetHeight() : depth_map->GetHeight();

    used_images_.at(image_idx) = true;

    InitFusedPixelMask(image_idx, width, height);

    depth_map_sizes_.at(image_idx) = std::make_pair(width, height);

    bitmap_scales_.at(image_idx) =
        std::make_pair(static_cast<float>(width) / image.GetWidth(),
                       static_cast<float>(height) / image.GetHeight());

    Eigen::Matrix<float, 3, 3, Eigen::RowMajor> K =
        Eigen::Map<const Eigen::Matrix<float, 3, 3, Eigen::RowMajor>>(
            image.GetK());
    K(0, 0) *= bitmap_scales_.at(image_idx).first;
    K(0, 2) *= bitmap_scales_.at(image_idx).first;
    K(1, 1) *= bitmap_scales_.at(image_idx).second;
    K(1, 2) *= bitmap_scales_.at(image_idx).second;
    K(0, 2) -= 0.5f;
    K(1, 2) -= 0.5f;

    ComposeProjectionMatrix(
        K.data(), image.GetR(), image.GetT(), P_.at(image_idx).data());
    ComposeInverseProjectionMatrix(
        K.data(), image.GetR(), image.GetT(), inv_P_.at(image_idx).data());
    inv_R_.at(image_idx) =
        Eigen::Map<const Eigen::Matrix<float, 3, 3, Eigen::RowMajor>>(
            image.GetR())
            .transpose();
  }

  LOG(INFO) << StringPrintf("Starting fusion with %d threads", num_threads);
  ThreadPool thread_pool(num_threads);

  // Using a row stride of 10 to avoid starting parallel processing in rows that
  // are too close to each other which may lead to duplicated work, since nearby
  // pixels are likely to get fused into the same point.
  const int kRowStride = 10;
  auto ProcessImageRows = [&, this](const int row_start,
                                    const int height,
                                    const int width,
                                    const int image_idx) {
    const auto& fused_pixel_mask = fused_pixel_masks_[image_idx];
    FusionBuffers buffers;
    buffers.packed = packed.empty() ? nullptr : packed.data();
    buffers.cache = cache.get();
    const int row_end = std::min(height, row_start + kRowStride);
    const int thread_id = thread_pool.GetThreadIndex();
    for (int row = row_start; row < row_end; ++row) {
      for (int col = 0; col < width; ++col) {
        if (fused_pixel_mask[static_cast<size_t>(row) * width + col].load(
                std::memory_order_relaxed) > 0) {
          continue;
        }
        Fuse(thread_id, image_idx, row, col, buffers);
      }
    }
  };

  size_t num_fused_images = 0;
  size_t total_fused_points = 0;
  for (int image_idx = 0; image_idx >= 0;
       image_idx = internal::FindNextImage(
           overlapping_images_, used_images_, fused_images_, image_idx)) {
    if (CheckIfStopped()) {
      break;
    }

    Timer timer;
    timer.Start();

    LOG(INFO) << StringPrintf("Fusing image [%d/%d] with index %d",
                              num_fused_images + 1,
                              model.images.size(),
                              image_idx)
              << std::flush;

    const int width = depth_map_sizes_.at(image_idx).first;
    const int height = depth_map_sizes_.at(image_idx).second;

    for (int row_start = 0; row_start < height; row_start += kRowStride) {
      thread_pool.AddTask(
          ProcessImageRows, row_start, height, width, image_idx);
    }
    thread_pool.Wait();

    num_fused_images += 1;
    fused_images_.at(image_idx) = true;
    if (!options_.use_cache && used_images_.at(image_idx)) {
      // Row tasks have joined, and later traversal skips fused images.
      if (cache) {
        cache->Retire(image_idx);
      } else if (!packed.empty() && !packed[image_idx].blocks.empty()) {
        packed[image_idx] = {};
      } else {
        workspace_->ReleaseEagerImageInputs(image_idx);
      }
    }

    total_fused_points = 0;
    for (const auto& task_fused_points : task_fused_points_) {
      total_fused_points += task_fused_points.size();
    }
    LOG(INFO) << StringPrintf(
        " in %.3fs (%d points)", timer.ElapsedSeconds(), total_fused_points);
  }

  // Row tasks have joined and the gather only reads worker outputs.
  cache.reset();
  packed.clear();
  workspace_.reset();

  fused_points_.reserve(total_fused_points);
  fused_points_visibility_.reserve(total_fused_points);
  for (size_t thread_id = 0; thread_id < task_fused_points_.size();
       ++thread_id) {
    fused_points_.insert(fused_points_.end(),
                         task_fused_points_[thread_id].begin(),
                         task_fused_points_[thread_id].end());
    std::vector<PlyPoint>().swap(task_fused_points_[thread_id]);

    fused_points_visibility_.insert(
        fused_points_visibility_.end(),
        std::make_move_iterator(
            task_fused_points_visibility_[thread_id].begin()),
        std::make_move_iterator(
            task_fused_points_visibility_[thread_id].end()));
    std::vector<std::vector<int>>().swap(
        task_fused_points_visibility_[thread_id]);
  }

  if (fused_points_.empty()) {
    LOG(WARNING)
        << "Could not fuse any points. This is likely caused by "
           "incorrect settings - filtering must be enabled for the last "
           "call to patch match stereo.";
  }

  LOG(INFO) << "Number of fused points: " << fused_points_.size();
  run_timer.PrintMinutes();
}

void StereoFusion::InitFusedPixelMask(int image_idx,
                                      size_t width,
                                      size_t height) {
  Bitmap mask;
  auto& fused_pixel_mask = fused_pixel_masks_.at(image_idx);
  const std::string mask_image_name =
      workspace_->GetModel().GetImageName(image_idx);
  auto mask_path = options_.mask_path / (mask_image_name + ".png");
  if (!ExistsFile(mask_path) && HasFileExtension(mask_image_name, ".png")) {
    mask_path = options_.mask_path / mask_image_name;
  }
  // Keep explicit initialization for C++17 portability.
  fused_pixel_mask = std::vector<std::atomic<char>>(width * height);
  if (!options_.mask_path.empty() && ExistsFile(mask_path) &&
      mask.Read(mask_path, false)) {
    mask.Rescale(static_cast<int>(width),
                 static_cast<int>(height),
                 Bitmap::RescaleFilter::kBox);
    for (size_t row = 0; row < height; ++row) {
      for (size_t col = 0; col < width; ++col) {
        const auto color = mask.GetPixel(col, row);
        std::atomic_init(&fused_pixel_mask[row * width + col],
                         static_cast<char>(!color || color->r == 0));
      }
    }
  } else {
    for (auto& pixel : fused_pixel_mask) {
      std::atomic_init(&pixel, char{0});
    }
  }
}

void StereoFusion::Fuse(const int thread_id,
                        const int image_idx,
                        const int row,
                        const int col,
                        FusionBuffers& buffers) {
  buffers.Clear();

  // Next points to fuse.
  auto& fusion_queue = buffers.fusion_queue;
  fusion_queue.emplace_back(image_idx, row, col, 0);

  Eigen::Vector4f fused_ref_point = Eigen::Vector4f::Zero();
  Eigen::Vector3f fused_ref_normal = Eigen::Vector3f::Zero();

  // Points of different pixels of the currently point to be fused.
  auto& fused_point_x = buffers.fused_point_x;
  auto& fused_point_y = buffers.fused_point_y;
  auto& fused_point_z = buffers.fused_point_z;
  auto& fused_point_nx = buffers.fused_point_nx;
  auto& fused_point_ny = buffers.fused_point_ny;
  auto& fused_point_nz = buffers.fused_point_nz;
  auto& fused_point_r = buffers.fused_point_r;
  auto& fused_point_g = buffers.fused_point_g;
  auto& fused_point_b = buffers.fused_point_b;
  FlatHashSet<int> fused_point_visibility;

  while (!fusion_queue.empty()) {
    const auto data = fusion_queue.back();
    const int image_idx = data.image_idx;
    const int row = data.row;
    const int col = data.col;
    const int traversal_depth = data.traversal_depth;

    fusion_queue.pop_back();

    // Check if pixel already fused.
    const int width = depth_map_sizes_.at(image_idx).first;
    const size_t pixel = static_cast<size_t>(row) * width + col;
    auto& fused_pixel = fused_pixel_masks_.at(image_idx)[pixel];
    // The flag carries only its own value; it does not publish point data.
    if (fused_pixel.load(std::memory_order_relaxed) > 0) {
      continue;
    }

    const PackedImage::Sample* sample = nullptr;
    PackedImage::Sample tile_sample;
    const char* tile_color = nullptr;
    if (buffers.cache) {
      size_t index;
      const auto* tile =
          buffers.cache->Get(image_idx, row, col, buffers.local, index);
      if (!tile) continue;
      tile_color = tile->Get(index, tile_sample);
      if (!tile_color) continue;
      sample = &tile_sample;
    } else if (buffers.packed && !buffers.packed[image_idx].blocks.empty()) {
      sample = buffers.packed[image_idx].Get(pixel);
      if (!sample) continue;
    }
    const float depth = sample
                            ? sample->depth
                            : workspace_->GetDepthMap(image_idx).Get(row, col);

    // Pixels with negative depth are filtered.
    if (depth <= 0.0f) {
      continue;
    }

    // If the traversal depth is greater than zero, the initial reference
    // pixel has already been added and we need to check for consistency.
    if (traversal_depth > 0) {
      // Project reference point into current view.
      const Eigen::Vector3f proj = P_.at(image_idx) * fused_ref_point;

      // Depth error of reference depth with current depth.
      const float depth_error = std::abs((proj(2) - depth) / depth);
      if (depth_error > options_.max_depth_error) {
        continue;
      }

      // Reprojection error reference point in the current view.
      const float col_diff = proj(0) / proj(2) - col;
      const float row_diff = proj(1) / proj(2) - row;
      const float squared_reproj_error =
          col_diff * col_diff + row_diff * row_diff;
      if (squared_reproj_error > max_squared_reproj_error_) {
        continue;
      }
    }

    // Determine normal direction in global reference frame.
    Eigen::Vector3f local_normal;
    if (sample) {
      local_normal = Eigen::Map<const Eigen::Vector3f>(sample->normal);
    } else {
      const auto& map = workspace_->GetNormalMap(image_idx);
      local_normal = {
          map.Get(row, col, 0), map.Get(row, col, 1), map.Get(row, col, 2)};
    }
    const Eigen::Vector3f normal = inv_R_.at(image_idx) * local_normal;

    // Check for consistent normal direction with reference normal.
    if (traversal_depth > 0) {
      const float cos_normal_error = fused_ref_normal.dot(normal);
      if (cos_normal_error < min_cos_normal_error_) {
        continue;
      }
    }

    // Determine 3D location of current depth value.
    const Eigen::Vector3f xyz =
        inv_P_.at(image_idx) *
        Eigen::Vector4f(col * depth, row * depth, depth, 1.0f);

    // Read the color of the pixel.
    const auto& bitmap_scale = bitmap_scales_.at(image_idx);
    BitmapColor<uint8_t> color;
    if (tile_color) {
      std::memcpy(&color, tile_color, sizeof(color));
    } else if (sample) {
      color = buffers.packed[image_idx].Color(sample);
    } else {
      color = workspace_->GetBitmap(image_idx)
                  .InterpolateNearestNeighbor(col / bitmap_scale.first,
                                              row / bitmap_scale.second)
                  .value_or(BitmapColor<uint8_t>(0));
    }

    // Another traversal may have claimed this pixel during the checks above.
    if (fused_pixel.exchange(1, std::memory_order_relaxed) != 0) {
      continue;
    }

    // Pixels out of bounds are filtered
    if (xyz(0) < options_.bounding_box.first(0) ||
        xyz(1) < options_.bounding_box.first(1) ||
        xyz(2) < options_.bounding_box.first(2) ||
        xyz(0) > options_.bounding_box.second(0) ||
        xyz(1) > options_.bounding_box.second(1) ||
        xyz(2) > options_.bounding_box.second(2)) {
      continue;
    }

    // Accumulate statistics for fused point.
    fused_point_x.push_back(xyz(0));
    fused_point_y.push_back(xyz(1));
    fused_point_z.push_back(xyz(2));
    fused_point_nx.push_back(normal(0));
    fused_point_ny.push_back(normal(1));
    fused_point_nz.push_back(normal(2));
    fused_point_r.push_back(color.r);
    fused_point_g.push_back(color.g);
    fused_point_b.push_back(color.b);
    fused_point_visibility.insert(image_idx);

    // Remember the first pixel as the reference.
    if (traversal_depth == 0) {
      fused_ref_point = Eigen::Vector4f(xyz(0), xyz(1), xyz(2), 1.0f);
      fused_ref_normal = normal;
    }

    if (fused_point_x.size() >= static_cast<size_t>(options_.max_num_pixels)) {
      break;
    }

    if (traversal_depth >= options_.max_traversal_depth - 1) {
      continue;
    }

    for (const auto next_image_idx : overlapping_images_.at(image_idx)) {
      if (!used_images_.at(next_image_idx) ||
          fused_images_.at(next_image_idx)) {
        continue;
      }

      const Eigen::Vector3f next_proj =
          P_.at(next_image_idx) * xyz.homogeneous();
      const int next_col =
          static_cast<int>(std::round(next_proj(0) / next_proj(2)));
      const int next_row =
          static_cast<int>(std::round(next_proj(1) / next_proj(2)));

      const auto& depth_map_size = depth_map_sizes_.at(next_image_idx);
      if (next_col < 0 || next_row < 0 || next_col >= depth_map_size.first ||
          next_row >= depth_map_size.second) {
        continue;
      }
      fusion_queue.emplace_back(
          next_image_idx, next_row, next_col, traversal_depth + 1);
    }
  }

  const size_t num_pixels = fused_point_x.size();
  if (num_pixels >= static_cast<size_t>(options_.min_num_pixels)) {
    PlyPoint fused_point;

    Eigen::Vector3f fused_normal;
    fused_normal.x() = Median(fused_point_nx);
    fused_normal.y() = Median(fused_point_ny);
    fused_normal.z() = Median(fused_point_nz);
    const float fused_normal_norm = fused_normal.norm();
    if (fused_normal_norm < std::numeric_limits<float>::epsilon()) {
      return;
    }

    fused_point.x = Median(fused_point_x);
    fused_point.y = Median(fused_point_y);
    fused_point.z = Median(fused_point_z);

    fused_point.nx = fused_normal.x() / fused_normal_norm;
    fused_point.ny = fused_normal.y() / fused_normal_norm;
    fused_point.nz = fused_normal.z() / fused_normal_norm;

    fused_point.r =
        TruncateCast<float, uint8_t>(std::round(Median(fused_point_r)));
    fused_point.g =
        TruncateCast<float, uint8_t>(std::round(Median(fused_point_g)));
    fused_point.b =
        TruncateCast<float, uint8_t>(std::round(Median(fused_point_b)));

    task_fused_points_[thread_id].push_back(fused_point);
    task_fused_points_visibility_[thread_id].emplace_back(
        fused_point_visibility.begin(), fused_point_visibility.end());
  }
}

void WritePointsVisibility(
    const std::filesystem::path& path,
    const std::vector<std::vector<int>>& points_visibility) {
  std::fstream file(path, std::ios::out | std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);

  WriteBinaryLittleEndian<uint64_t>(&file, points_visibility.size());

  for (const auto& visibility : points_visibility) {
    WriteBinaryLittleEndian<uint32_t>(&file, visibility.size());
    for (const auto& image_idx : visibility) {
      WriteBinaryLittleEndian<uint32_t>(&file, image_idx);
    }
  }
}

std::vector<std::vector<int>> ReadPointsVisibility(
    const std::filesystem::path& path, size_t num_points) {
  std::fstream file(path, std::ios::in | std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);

  const size_t file_num_points = ReadBinaryLittleEndian<uint64_t>(&file);
  THROW_CHECK_EQ(file_num_points, num_points);

  std::vector<std::vector<int>> visibility(num_points);
  for (size_t i = 0; i < num_points; ++i) {
    const uint32_t num_visible = ReadBinaryLittleEndian<uint32_t>(&file);
    visibility[i].resize(num_visible);
    for (uint32_t j = 0; j < num_visible; ++j) {
      visibility[i][j] =
          static_cast<int>(ReadBinaryLittleEndian<uint32_t>(&file));
    }
  }
  return visibility;
}

}  // namespace mvs
}  // namespace colmap

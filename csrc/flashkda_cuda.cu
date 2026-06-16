// Copyright 2026 INT21 AI
// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <optional>

namespace {

constexpr int kChunk = 16;
constexpr int kD = 128;
constexpr int kWorkspaceAlign = 128;
constexpr int kStateRowBlocks = kD / kChunk;
constexpr int kFixedRecurrenceSplitsDefault = 2;
constexpr int kFixedRecurrenceSplitsH32 = 4;
constexpr int kTileElems = kChunk * kD;
constexpr int kLmElems = kChunk * kChunk;
constexpr int kTmaMapCapacity = 16;
constexpr int kPrepStride = 136;
constexpr int kPrepTileElems = kChunk * kPrepStride;
// Padded shared strides reduce tensor-core shared-bank conflicts while keeping the
// external workspace and final-state tensors compact.
constexpr int kStateTileStride = 24;
constexpr int kStateTileElems = kChunk * kStateTileStride;
constexpr int kCompactStateTileElems = kChunk * kChunk;
constexpr int kStateElems = (kD / kChunk) * (kD / kChunk) * kStateTileElems;
constexpr int kCompactStateElems =
    (kD / kChunk) * (kD / kChunk) * kCompactStateTileElems;
constexpr int kUTileStride = 24;
constexpr int kUTileElems = (kD / kChunk) * kChunk * kUTileStride;
constexpr int kVStageStride = 136;
constexpr int kVStageElems = kChunk * kVStageStride;
constexpr int kBetaStageStride = kChunk;
constexpr bool kUseTmaV = false;
constexpr bool kUseTmaKd = false;
constexpr bool kUseTmaQd = false;
constexpr bool kUseTmaKr = true;
constexpr bool kUseTmaGtLate = true;
constexpr bool kUseTmaKrPair = false;
constexpr bool kUseTmaOut = false;
constexpr bool kUseTmaPrepareKrStore = true;
constexpr bool kUseTmaPrepareKdQdStore = true;
constexpr bool kUseTmaPrepareKdQdWideStore = true;
constexpr bool kUseTmaPrepareGtStore = true;
constexpr bool kUseTmaPrepareLmStore = false;
constexpr bool kUseTmaPrepareInputLoad = false;
constexpr bool kUseTmaPrepareDescriptorPrefetch = false;
constexpr bool kUseTmaPrepareStoreWait = false;
constexpr bool kUseTmaKrRecurrence = true;
constexpr bool kUseFixedRecurrenceSplit = true;
constexpr bool kUseFixedLegacyRowwiseUpdate = false;
constexpr bool kUseCombinedKdQdKrTma = false;
constexpr bool kUseCombinedKdQdKrTmaTriple = false;
constexpr bool kPrefetchTmaDescriptors = false;
constexpr bool kUseDualColRecurrence = true;
constexpr bool kUseTmaTile3D = false;
constexpr bool kUseTmaKr1D = false;
constexpr bool kUseTmaKrWide2D = true;
constexpr int kKrTmaWideDim = 256;
constexpr int kKrTmaWideRows = kTileElems / kKrTmaWideDim;
constexpr bool kUseAllThreadKrTmaWait = false;
constexpr bool kUseWarpKrTmaWaitPreload = true;
constexpr bool kUseKrTmaLookahead = true;
constexpr bool kUseKrTmaGrouped = false;
constexpr int kKrTmaGroupSize = 2;
constexpr bool kSkipUnitQkRenorm = true;
constexpr bool kAssumeQkPreNormalized = true;
template <bool FullTile>
constexpr bool use_tma_v() {
  return FullTile && kUseTmaV;
}
template <bool FullTile>
constexpr bool use_combined_kdqkr_tma() {
  return FullTile && kUseCombinedKdQdKrTma;
}
template <bool FullTile>
constexpr bool use_combined_kdqkr_tma_triple() {
  return use_combined_kdqkr_tma<FullTile>() && kUseCombinedKdQdKrTmaTriple;
}
template <bool FullTile>
constexpr bool use_tma_kd() {
  return (FullTile && kUseTmaKd) || use_combined_kdqkr_tma<FullTile>();
}
template <bool FullTile>
constexpr bool use_tma_qd() {
  return (FullTile && kUseTmaQd) || use_combined_kdqkr_tma<FullTile>();
}
template <bool FullTile>
constexpr bool use_tma_kr() {
  return kUseTmaKr || use_combined_kdqkr_tma<FullTile>();
}
template <bool FullTile>
constexpr bool use_tma_kd_separate() {
  return FullTile && kUseTmaKd && !kUseCombinedKdQdKrTma;
}
template <bool FullTile>
constexpr bool use_tma_qd_separate() {
  return FullTile && kUseTmaQd && !kUseCombinedKdQdKrTma;
}
template <bool FullTile>
constexpr bool use_tma_kr_pair() {
  return FullTile && kUseTmaKrPair && kUseTmaKr &&
      !kUseTmaKd && !kUseTmaQd && !kUseCombinedKdQdKrTma && !kUseTmaV;
}
template <bool FullTile>
constexpr bool use_tma_kr_separate() {
  return kUseTmaKr && !use_combined_kdqkr_tma<FullTile>() &&
      !use_tma_kr_pair<FullTile>();
}
template <bool FullTile>
constexpr bool use_kr_tma_grouped() {
  return FullTile && kUseKrTmaGrouped && use_tma_kr_separate<FullTile>() &&
      !kUseTmaV && !kUseTmaKd && !kUseTmaQd && !kUseCombinedKdQdKrTma &&
      !kUseTmaGtLate;
}
template <bool FullTile>
constexpr bool use_kr_tma_lookahead() {
  return FullTile && kUseKrTmaLookahead && !use_kr_tma_grouped<FullTile>() &&
      use_tma_kr_separate<FullTile>() && !kUseTmaGtLate;
}
template <bool FullTile>
constexpr bool use_tma_kr_only() {
  return use_tma_kr<FullTile>() &&
      !use_tma_kd<FullTile>() &&
      !use_tma_qd<FullTile>();
}
template <bool FullTile>
constexpr uint32_t tma_early_stage_bytes() {
  return ((use_tma_v<FullTile>() ? kTileElems : 0u) +
          (use_tma_kd_separate<FullTile>() ? kTileElems : 0u) +
          (use_tma_qd_separate<FullTile>() ? kTileElems : 0u) +
          (use_combined_kdqkr_tma<FullTile>() &&
                   !use_combined_kdqkr_tma_triple<FullTile>()
               ? kTileElems
               : 0u)) *
      sizeof(__nv_bfloat16);
}
template <bool FullTile>
constexpr uint32_t tma_kr_stage_bytes() {
  return ((use_tma_kr_separate<FullTile>() ? kTileElems : 0u) +
          (kUseTmaGtLate ? kD : 0u)) *
      sizeof(__nv_bfloat16);
}
template <bool FullTile>
constexpr uint32_t tma_input_stage_bytes() {
  return tma_early_stage_bytes<FullTile>() + tma_kr_stage_bytes<FullTile>();
}
template <bool FullTile>
constexpr bool use_compact_kr_tma_barriers() {
  return use_tma_kr_separate<FullTile>() && tma_early_stage_bytes<FullTile>() == 0;
}
template <bool FullTile>
constexpr int kr_tma_stage_count() {
  if constexpr (use_kr_tma_grouped<FullTile>()) {
    return 2 * kKrTmaGroupSize;
  }
  return use_kr_tma_lookahead<FullTile>() ? 3 : 2;
}
template <bool FullTile>
__device__ __forceinline__ int kr_tma_barrier_slot(int stage) {
  if constexpr (use_kr_tma_grouped<FullTile>()) {
    return stage / kKrTmaGroupSize;
  }
  if constexpr (use_compact_kr_tma_barriers<FullTile>()) {
    return stage;
  }
  return 2 * stage + 1;
}
template <bool FullTile>
__device__ __forceinline__ int kr_tma_phase(int tile) {
  if constexpr (use_kr_tma_grouped<FullTile>()) {
    return ((tile / kKrTmaGroupSize) >> 1) & 1;
  }
  if constexpr (use_kr_tma_lookahead<FullTile>()) {
    return (tile / kr_tma_stage_count<FullTile>()) & 1;
  }
  return (tile >> 1) & 1;
}
template <bool FullTile>
constexpr int tma_barrier_count() {
  if constexpr (use_kr_tma_grouped<FullTile>()) {
    return 2;
  }
  return use_compact_kr_tma_barriers<FullTile>()
      ? kr_tma_stage_count<FullTile>()
      : 2 * kr_tma_stage_count<FullTile>();
}
constexpr int kLmStageStride = 16;
constexpr int kLmStageElems = kChunk * kLmStageStride;
constexpr int kThreads = 256;
constexpr float kLog2e = 1.4426950408889634f;

struct WorkspacePtrs {
  __nv_bfloat16* kd;
  __nv_bfloat16* qd;
  __nv_bfloat16* kr;
  __nv_bfloat16* gt;
  __nv_bfloat16* beta_act;
  __nv_bfloat16* inv;
  __nv_bfloat16* mqk;
  int2* prepare_tile_meta;
  int2* prepare_full_tile_meta;
  int4* prepare_tail_tile_meta;
  int4* sequence_meta;
  CUtensorMap* tma_maps;
};

struct TmaInputMaps {
  CUtensorMap const* v;
  CUtensorMap const* kdqkr;
  CUtensorMap const* kd;
  CUtensorMap const* qd;
  CUtensorMap const* kr;
  CUtensorMap const* kr_pair;
  CUtensorMap const* gt;
  CUtensorMap const* beta_act;
  CUtensorMap const* inv;
  CUtensorMap const* mqk;
  CUtensorMap const* out;
};

struct KrTmaInputMap {
  CUtensorMap const* kr;
};

constexpr bool kUseKrOnlyTmaAbi =
    kUseTmaKr && !kUseTmaKd && !kUseTmaQd && !kUseTmaV &&
    !kUseTmaKrPair && !kUseCombinedKdQdKrTma && !kUseTmaGtLate &&
    !kUseTmaOut;

int64_t total_tiles_upper(int64_t total_t, int64_t n_seq) {
  return (total_t + kChunk - 1) / kChunk + n_seq - 1;
}

int64_t align_up_i64(int64_t value, int64_t align) {
  return (value + align - 1) & ~(align - 1);
}

int64_t get_workspace_size_impl(int64_t total_t, int64_t h, int64_t n_seq) {
  int64_t total_tiles = total_tiles_upper(total_t, n_seq);
  int64_t n_ht = h * total_tiles;
  int64_t offset = 0;
  auto add = [&offset](int64_t bytes) {
    offset = align_up_i64(offset, kWorkspaceAlign);
    offset += bytes;
  };
  add(n_ht * kTileElems * int64_t(sizeof(__nv_bfloat16)));  // kd
  add(n_ht * kTileElems * int64_t(sizeof(__nv_bfloat16)));  // qd
  add(n_ht * kTileElems * int64_t(sizeof(__nv_bfloat16)));  // kr
  add(n_ht * kD * int64_t(sizeof(__nv_bfloat16)));          // gt
  add(n_ht * kChunk * int64_t(sizeof(__nv_bfloat16)));      // beta_act
  add(n_ht * kLmElems * int64_t(sizeof(__nv_bfloat16)));    // inv
  add(n_ht * kLmElems * int64_t(sizeof(__nv_bfloat16)));    // mqk
  add(total_tiles * int64_t(sizeof(int2)));                  // prepare tile metadata
  add(total_tiles * int64_t(sizeof(int2)));                  // full prepare tile metadata
  add(n_seq * int64_t(sizeof(int4)));                        // tail prepare tile metadata
  add(n_seq * int64_t(sizeof(int4)));                        // sequence metadata
  add(kTmaMapCapacity * int64_t(sizeof(CUtensorMap)));       // TMA descriptors
  return align_up_i64(offset, kWorkspaceAlign);
}

WorkspacePtrs workspace_ptrs(void* workspace, int h, int total_tiles, int n_seq) {
  int64_t n_ht = int64_t(h) * total_tiles;
  auto* base = reinterpret_cast<unsigned char*>(workspace);
  int64_t offset = 0;
  auto next = [&offset](int64_t bytes) {
    int64_t current = align_up_i64(offset, kWorkspaceAlign);
    offset = current + bytes;
    return current;
  };
  WorkspacePtrs p;
  p.kd = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kTileElems * int64_t(sizeof(__nv_bfloat16))));
  p.qd = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kTileElems * int64_t(sizeof(__nv_bfloat16))));
  p.kr = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kTileElems * int64_t(sizeof(__nv_bfloat16))));
  p.gt = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kD * int64_t(sizeof(__nv_bfloat16))));
  p.beta_act = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kChunk * int64_t(sizeof(__nv_bfloat16))));
  p.inv = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kLmElems * int64_t(sizeof(__nv_bfloat16))));
  p.mqk = reinterpret_cast<__nv_bfloat16*>(
      base + next(n_ht * kLmElems * int64_t(sizeof(__nv_bfloat16))));
  p.prepare_tile_meta = reinterpret_cast<int2*>(
      base + next(total_tiles * int64_t(sizeof(int2))));
  p.prepare_full_tile_meta = reinterpret_cast<int2*>(
      base + next(total_tiles * int64_t(sizeof(int2))));
  p.prepare_tail_tile_meta = reinterpret_cast<int4*>(
      base + next(n_seq * int64_t(sizeof(int4))));
  p.sequence_meta = reinterpret_cast<int4*>(
      base + next(n_seq * int64_t(sizeof(int4))));
  p.tma_maps = reinterpret_cast<CUtensorMap*>(
      base + next(kTmaMapCapacity * int64_t(sizeof(CUtensorMap))));
  return p;
}

void cu_check(CUresult status, char const* expr) {
  if (status == CUDA_SUCCESS) {
    return;
  }
  char const* name = nullptr;
  char const* str = nullptr;
  cuGetErrorName(status, &name);
  cuGetErrorString(status, &str);
  TORCH_CHECK(
      false,
      expr,
      " failed: ",
      name ? name : "?",
      " - ",
      str ? str : "?");
}

#define CU_CHECK(expr) cu_check((expr), #expr)

enum class TmaMapKind : int {
  Tile1D,
  Tile2DWide,
  Tile3D,
  Tile2D,
  Tile2DPair,
  KdQdKr4D,
  Line2D,
  LocalMatrix3D,
  Output3D,
};

CUtensorMap make_tma_map_tile3d(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[3] = {
      static_cast<uint64_t>(kD),
      static_cast<uint64_t>(kChunk),
      static_cast<uint64_t>(outer)};
  uint64_t global_stride[2] = {
      static_cast<uint64_t>(kD) * sizeof(__nv_bfloat16),
      static_cast<uint64_t>(kChunk) * kD * sizeof(__nv_bfloat16)};
  uint32_t box_dim[3] = {
      static_cast<uint32_t>(kD),
      static_cast<uint32_t>(kChunk),
      1u};
  uint32_t elem_stride[3] = {1u, 1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_tile1d(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[1] = {
      static_cast<uint64_t>(outer) * kTileElems};
  uint32_t box_dim[1] = {
      static_cast<uint32_t>(kTileElems)};
  uint32_t elem_stride[1] = {1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      1,
      ptr,
      global_dim,
      nullptr,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_tile2d(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[2] = {
      static_cast<uint64_t>(kD),
      static_cast<uint64_t>(outer) * kChunk};
  uint64_t global_stride[1] = {
      static_cast<uint64_t>(kD) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[2] = {
      static_cast<uint32_t>(kD),
      static_cast<uint32_t>(kChunk)};
  uint32_t elem_stride[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_tile2d_wide(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[2] = {
      static_cast<uint64_t>(kKrTmaWideDim),
      static_cast<uint64_t>(outer) * kKrTmaWideRows};
  uint64_t global_stride[1] = {
      static_cast<uint64_t>(kKrTmaWideDim) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[2] = {
      static_cast<uint32_t>(kKrTmaWideDim),
      static_cast<uint32_t>(kKrTmaWideRows)};
  uint32_t elem_stride[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_tile2d_pair(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[2] = {
      static_cast<uint64_t>(kD),
      static_cast<uint64_t>(outer) * kChunk};
  uint64_t global_stride[1] = {
      static_cast<uint64_t>(kD) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[2] = {
      static_cast<uint32_t>(kD),
      static_cast<uint32_t>(2 * kChunk)};
  uint32_t elem_stride[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_kdqkr4d(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[4] = {
      static_cast<uint64_t>(kD),
      static_cast<uint64_t>(kChunk),
      3u,
      static_cast<uint64_t>(outer)};
  uint64_t global_stride[3] = {
      static_cast<uint64_t>(kD) * sizeof(__nv_bfloat16),
      static_cast<uint64_t>(outer) * kTileElems * sizeof(__nv_bfloat16),
      static_cast<uint64_t>(kTileElems) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[4] = {
      static_cast<uint32_t>(kD),
      static_cast<uint32_t>(kChunk),
      3u,
      1u};
  uint32_t elem_stride[4] = {1u, 1u, 1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      4,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_line2d(__nv_bfloat16* ptr, int extent, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[2] = {
      static_cast<uint64_t>(extent),
      static_cast<uint64_t>(outer)};
  uint64_t global_stride[1] = {
      static_cast<uint64_t>(extent) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[2] = {static_cast<uint32_t>(extent), 1u};
  uint32_t elem_stride[2] = {1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_lm3d(__nv_bfloat16* ptr, int outer) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[3] = {
      static_cast<uint64_t>(kChunk),
      static_cast<uint64_t>(kChunk),
      static_cast<uint64_t>(outer)};
  uint64_t global_stride[2] = {
      static_cast<uint64_t>(kChunk) * sizeof(__nv_bfloat16),
      static_cast<uint64_t>(kLmElems) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[3] = {
      static_cast<uint32_t>(kChunk),
      static_cast<uint32_t>(kChunk),
      1u};
  uint32_t elem_stride[3] = {1u, 1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

CUtensorMap make_tma_map_output3d(__nv_bfloat16* ptr, int total_t, int h_count) {
  alignas(64) CUtensorMap tensor_map{};
  uint64_t global_dim[3] = {
      static_cast<uint64_t>(kD),
      static_cast<uint64_t>(total_t),
      static_cast<uint64_t>(h_count)};
  uint64_t global_stride[2] = {
      static_cast<uint64_t>(h_count) * kD * sizeof(__nv_bfloat16),
      static_cast<uint64_t>(kD) * sizeof(__nv_bfloat16)};
  uint32_t box_dim[3] = {
      static_cast<uint32_t>(kD),
      static_cast<uint32_t>(kChunk),
      1u};
  uint32_t elem_stride[3] = {1u, 1u, 1u};
  CU_CHECK(cuTensorMapEncodeTiled(
      &tensor_map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      3,
      ptr,
      global_dim,
      global_stride,
      box_dim,
      elem_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tensor_map;
}

struct TmaMapArena {
  CUtensorMap* device_maps;
  cudaStream_t stream;
  alignas(64) CUtensorMap host_maps[kTmaMapCapacity]{};
  int count = 0;

  CUtensorMap const* add(
      __nv_bfloat16* ptr,
      int outer,
      TmaMapKind kind,
      int extent = 0) {
    TORCH_CHECK(count < kTmaMapCapacity, "too many TMA descriptors");
    CUtensorMap& host_map = host_maps[count];
    if (kind == TmaMapKind::Tile1D) {
      host_map = make_tma_map_tile1d(ptr, outer);
    } else if (kind == TmaMapKind::Tile2DWide) {
      host_map = make_tma_map_tile2d_wide(ptr, outer);
    } else if (kind == TmaMapKind::Tile3D) {
      host_map = make_tma_map_tile3d(ptr, outer);
    } else if (kind == TmaMapKind::Tile2D) {
      host_map = make_tma_map_tile2d(ptr, outer);
    } else if (kind == TmaMapKind::Tile2DPair) {
      host_map = make_tma_map_tile2d_pair(ptr, outer);
    } else if (kind == TmaMapKind::KdQdKr4D) {
      host_map = make_tma_map_kdqkr4d(ptr, outer);
    } else if (kind == TmaMapKind::LocalMatrix3D) {
      host_map = make_tma_map_lm3d(ptr, outer);
    } else if (kind == TmaMapKind::Output3D) {
      host_map = make_tma_map_output3d(ptr, outer, extent);
    } else {
      host_map = make_tma_map_line2d(ptr, extent, outer);
    }
    return device_maps + count++;
  }

  void upload() {
    if (count == 0) {
      return;
    }
    C10_CUDA_CHECK(cudaMemcpyAsync(
        device_maps,
        host_maps,
        count * sizeof(CUtensorMap),
        cudaMemcpyHostToDevice,
        stream));
  }
};

TmaInputMaps make_tma_input_maps(
    TmaMapArena& arena,
    WorkspacePtrs ws,
    int h_count,
    int total_tiles) {
  int outer = h_count * total_tiles;
  TmaInputMaps maps{};
  if (kUseCombinedKdQdKrTma) {
    maps = TmaInputMaps{
        nullptr,
        arena.add(ws.kd, outer, TmaMapKind::KdQdKr4D),
        kUseTmaPrepareKdQdStore ? arena.add(
            ws.kd,
            outer,
            kUseTmaPrepareKdQdWideStore
                ? TmaMapKind::Tile2DWide
                : (kUseTmaTile3D ? TmaMapKind::Tile3D : TmaMapKind::Tile2D)) : nullptr,
        kUseTmaPrepareKdQdStore ? arena.add(
            ws.qd,
            outer,
            kUseTmaPrepareKdQdWideStore
                ? TmaMapKind::Tile2DWide
                : (kUseTmaTile3D ? TmaMapKind::Tile3D : TmaMapKind::Tile2D)) : nullptr,
        arena.add(ws.kr, outer, TmaMapKind::Tile2D),
        nullptr,
        (kUseTmaGtLate || kUseTmaPrepareGtStore)
            ? arena.add(ws.gt, outer, TmaMapKind::Line2D, kD)
            : nullptr,
        nullptr,
        kUseTmaPrepareLmStore
            ? arena.add(ws.inv, outer, TmaMapKind::Line2D, kLmElems)
            : nullptr,
        kUseTmaPrepareLmStore
            ? arena.add(ws.mqk, outer, TmaMapKind::Line2D, kLmElems)
            : nullptr,
        nullptr,
    };
  } else {
    maps = TmaInputMaps{
        nullptr,
        nullptr,
        (kUseTmaKd || kUseTmaPrepareKdQdStore) ? arena.add(
                ws.kd,
                outer,
                kUseTmaPrepareKdQdWideStore
                    ? TmaMapKind::Tile2DWide
                    : (kUseTmaTile3D ? TmaMapKind::Tile3D : TmaMapKind::Tile2D)) : nullptr,
        (kUseTmaQd || kUseTmaPrepareKdQdStore) ? arena.add(
                ws.qd,
                outer,
                kUseTmaPrepareKdQdWideStore
                    ? TmaMapKind::Tile2DWide
                    : (kUseTmaTile3D ? TmaMapKind::Tile3D : TmaMapKind::Tile2D)) : nullptr,
        kUseTmaKr ? arena.add(
              ws.kr,
              outer,
              kUseTmaKr1D ? TmaMapKind::Tile1D
                          : (kUseTmaKrWide2D ? TmaMapKind::Tile2DWide
                                             : (kUseTmaTile3D ? TmaMapKind::Tile3D
                                                              : TmaMapKind::Tile2D))) : nullptr,
        kUseTmaKrPair ? arena.add(ws.kr, outer, TmaMapKind::Tile2DPair) : nullptr,
        (kUseTmaGtLate || kUseTmaPrepareGtStore)
            ? arena.add(ws.gt, outer, TmaMapKind::Line2D, kD)
            : nullptr,
        nullptr,
        kUseTmaPrepareLmStore
            ? arena.add(ws.inv, outer, TmaMapKind::Line2D, kLmElems)
            : nullptr,
        kUseTmaPrepareLmStore
            ? arena.add(ws.mqk, outer, TmaMapKind::Line2D, kLmElems)
            : nullptr,
        nullptr,
    };
  }
  return maps;
}

template <uintptr_t Align>
__device__ __forceinline__ unsigned char* align_smem(unsigned char* ptr) {
  uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
  p = (p + (Align - 1u)) & ~uintptr_t(Align - 1u);
  return reinterpret_cast<unsigned char*>(p);
}

__device__ __forceinline__ unsigned char* align16(unsigned char* ptr) {
  return align_smem<16>(ptr);
}

template <class T>
__device__ __forceinline__ T* smem_alloc(unsigned char*& ptr, int count) {
  ptr = align16(ptr);
  T* out = reinterpret_cast<T*>(ptr);
  ptr += sizeof(T) * count;
  return out;
}

template <class T, uintptr_t Align>
__device__ __forceinline__ T* smem_alloc_aligned(unsigned char*& ptr, int count) {
  ptr = align_smem<Align>(ptr);
  T* out = reinterpret_cast<T*>(ptr);
  ptr += sizeof(T) * count;
  return out;
}

template <bool UseTmaInputs, bool AlignForTma, class T>
__device__ __forceinline__ T* smem_alloc_recurrence_stage(unsigned char*& ptr, int count) {
  if constexpr (UseTmaInputs && AlignForTma) {
    return smem_alloc_aligned<T, 128>(ptr, count);
  } else {
    return smem_alloc<T>(ptr, count);
  }
}

__device__ __forceinline__ uint32_t smem_addr_u32(void const* ptr) {
  uint32_t addr;
  asm volatile(
      "{ .reg .u64 smem_addr; cvta.to.shared.u64 smem_addr, %1; "
      "cvt.u32.u64 %0, smem_addr; }\n"
      : "=r"(addr)
      : "l"(ptr));
  return addr;
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, void const* gmem_src) {
  uint32_t smem_addr = smem_addr_u32(smem_dst);
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :
      : "r"(smem_addr), "l"(gmem_src)
      : "memory");
}

__device__ __forceinline__ void cp_async_16_addr(
    uint32_t smem_addr,
    uint64_t gmem_addr) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :
      : "r"(smem_addr), "l"(gmem_addr)
      : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* barrier, int count) {
  uint32_t addr = smem_addr_u32(barrier);
  asm volatile(
      "mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count)
      : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(
    uint64_t* barrier,
    uint32_t bytes) {
  uint32_t addr = smem_addr_u32(barrier);
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::
          "r"(addr),
      "r"(bytes)
      : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* barrier, int phase) {
  uint32_t addr = smem_addr_u32(barrier);
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "wait_loop:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@p bra wait_done;\n"
      "bra wait_loop;\n"
      "wait_done:\n"
      "}\n"
      :: "r"(addr), "r"(phase)
      : "memory");
}

__device__ __forceinline__ void prefetch_tma_descriptor(
    CUtensorMap const* tensor_map) {
  uint64_t gmem_desc = reinterpret_cast<uint64_t>(tensor_map);
  asm volatile("prefetch.tensormap [%0];\n" :: "l"(gmem_desc) : "memory");
}

__device__ __forceinline__ void tma_load_3d(
    void* smem_ptr,
    CUtensorMap const* tensor_map,
    uint64_t* barrier,
    int c0,
    int c1,
    int c2) {
  uint32_t smem_addr = smem_addr_u32(smem_ptr);
  uint32_t barrier_addr = smem_addr_u32(barrier);
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4}], [%5];\n"
      :
      : "r"(smem_addr),
        "l"(tensor_map),
        "r"(c0),
        "r"(c1),
        "r"(c2),
        "r"(barrier_addr)
      : "memory");
}

__device__ __forceinline__ void tma_load_4d(
    void* smem_ptr,
    CUtensorMap const* tensor_map,
    uint64_t* barrier,
    int c0,
    int c1,
    int c2,
    int c3) {
  uint32_t smem_addr = smem_addr_u32(smem_ptr);
  uint32_t barrier_addr = smem_addr_u32(barrier);
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];\n"
      :
      : "r"(smem_addr),
        "l"(tensor_map),
        "r"(c0),
        "r"(c1),
        "r"(c2),
        "r"(c3),
        "r"(barrier_addr)
      : "memory");
}

__device__ __forceinline__ void tma_load_1d(
    void* smem_ptr,
    CUtensorMap const* tensor_map,
    uint64_t* barrier,
    int c0) {
  uint32_t smem_addr = smem_addr_u32(smem_ptr);
  uint32_t barrier_addr = smem_addr_u32(barrier);
  asm volatile(
      "cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2}], [%3];\n"
      :
      : "r"(smem_addr),
        "l"(tensor_map),
        "r"(c0),
        "r"(barrier_addr)
      : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_ptr,
    CUtensorMap const* tensor_map,
    uint64_t* barrier,
    int c0,
    int c1) {
  uint32_t smem_addr = smem_addr_u32(smem_ptr);
  uint32_t barrier_addr = smem_addr_u32(barrier);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      :
      : "r"(smem_addr),
        "l"(tensor_map),
        "r"(c0),
        "r"(c1),
        "r"(barrier_addr)
      : "memory");
}

__device__ __forceinline__ void tma_store_fence() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void tma_store_arrive() {
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void tma_store_wait0() {
  asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

__device__ __forceinline__ void tma_store_3d(
    CUtensorMap const* tensor_map,
    void const* smem_ptr,
    int c0,
    int c1,
    int c2) {
  uint32_t smem_addr = smem_addr_u32(smem_ptr);
  asm volatile(
      "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group "
      "[%0, {%2, %3, %4}], [%1];\n"
      :
      : "l"(tensor_map), "r"(smem_addr), "r"(c0), "r"(c1), "r"(c2)
	      : "memory");
}

__device__ __forceinline__ void tma_store_2d(
    CUtensorMap const* tensor_map,
    void const* smem_ptr,
    int c0,
    int c1) {
  uint32_t smem_addr = smem_addr_u32(smem_ptr);
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group "
      "[%0, {%2, %3}], [%1];\n"
      :
      : "l"(tensor_map), "r"(smem_addr), "r"(c0), "r"(c1)
      : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr) {
  uint32_t addr = smem_addr_u32(ptr);
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_addr(
    uint32_t (&dst)[4],
    uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr) {
  uint32_t addr = smem_addr_u32(ptr);
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans_addr(
    uint32_t (&dst)[4],
    uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    uint32_t const (&a)[4],
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    uint32_t (&d)[2],
    uint32_t const (&a)[4],
    uint32_t b0,
    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, "
      "{%2, %3, %4, %5}, "
      "{%6, %7}, "
      "{%0, %1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void load_rowmajor_m16n16_a(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  ldmatrix_x4(dst, ptr + row * stride + col);
}

__device__ __forceinline__ void load_rowmajor_m16n16_a_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  ldmatrix_x4_addr(dst, base_addr + uint32_t((row * stride + col) * sizeof(__nv_bfloat16)));
}

__device__ __forceinline__ void load_rowmajor_m16n16_b(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  ldmatrix_x4_trans(dst, ptr + row * stride + col);
}

__device__ __forceinline__ void load_rowmajor_m16n16_b_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  ldmatrix_x4_trans_addr(
      dst, base_addr + uint32_t((row * stride + col) * sizeof(__nv_bfloat16)));
}

__device__ __forceinline__ void load_rowmajor_transposed_m16n16_b(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  ldmatrix_x4(dst, ptr + row * stride + col);
}

__device__ __forceinline__ void load_rowmajor_transposed_m16n16_b_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  ldmatrix_x4_addr(dst, base_addr + uint32_t((row * stride + col) * sizeof(__nv_bfloat16)));
}

__device__ __forceinline__ void load_rowmajor_transposed_m16n16_a(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  uint32_t addr = smem_addr_u32(ptr + row * stride + col);
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %2, %1, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
}

__device__ __forceinline__ void load_rowmajor_transposed_m16n16_a_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int stride,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (group >> 1) << 3;
  uint32_t addr = base_addr + uint32_t((row * stride + col) * sizeof(__nv_bfloat16));
  asm volatile(
      "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %2, %1, %3}, [%4];\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
      : "r"(addr));
}

__device__ __forceinline__ int inter16_offset(int row, int col) {
  return (row & 7) * 8 + (row >> 3) * 64 + (col & 7) + (col >> 3) * 128;
}

__device__ __forceinline__ void load_inter_m16n16_a(
    uint32_t (&dst)[4],
    __nv_bfloat16 const* __restrict__ ptr,
    int col_block,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (col_block << 4) + ((group >> 1) << 3);
  ldmatrix_x4(dst, ptr + inter16_offset(row, col));
}

__device__ __forceinline__ void load_inter_m16n16_a_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int col_block,
    int lane) {
  int group = lane >> 3;
  int row = ((group & 1) << 3) + (lane & 7);
  int col = (col_block << 4) + ((group >> 1) << 3);
  ldmatrix_x4_addr(dst, base_addr + uint32_t(inter16_offset(row, col) * sizeof(__nv_bfloat16)));
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
  float y;
  asm volatile("cvt.f32.bf16 %0, %1;\n" : "=f"(y) : "h"(*reinterpret_cast<unsigned short*>(&x)));
  return y;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  return __float2bfloat16(x);
}

__device__ __forceinline__ __nv_bfloat16 bf16_add(__nv_bfloat16 a, __nv_bfloat16 b) {
  return f32_to_bf16(bf16_to_f32(a) + bf16_to_f32(b));
}

__device__ __forceinline__ __nv_bfloat16 bf16_sub(__nv_bfloat16 a, __nv_bfloat16 b) {
  return f32_to_bf16(bf16_to_f32(a) - bf16_to_f32(b));
}

__device__ __forceinline__ __nv_bfloat16 bf16_mul(__nv_bfloat16 a, __nv_bfloat16 b) {
  return f32_to_bf16(bf16_to_f32(a) * bf16_to_f32(b));
}

__device__ __forceinline__ __nv_bfloat162 bf162_load(
    __nv_bfloat16 const* __restrict__ ptr) {
  return *reinterpret_cast<__nv_bfloat162 const*>(ptr);
}

__device__ __forceinline__ void bf162_store(
    __nv_bfloat16* __restrict__ ptr,
    __nv_bfloat162 value) {
  *reinterpret_cast<__nv_bfloat162*>(ptr) = value;
}

__device__ __forceinline__ __nv_bfloat162 f322_to_bf162(float2 value) {
  return __float22bfloat162_rn(value);
}

__device__ __forceinline__ float2 bf162_to_f322(__nv_bfloat162 value) {
  return __bfloat1622float2(value);
}

__device__ __forceinline__ __nv_bfloat162 bf162_from_u32(uint32_t value) {
  return *reinterpret_cast<__nv_bfloat162*>(&value);
}

__device__ __forceinline__ float ptx_ex2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ptx_rcp(float x) {
  float y;
  asm volatile("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
  float y;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ptx_tanh(float x) {
  float y;
  asm volatile("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float sigmoid_tanh_approx(float x) {
  return ptx_tanh(0.5f * x) * 0.5f + 0.5f;
}

__device__ __forceinline__ int tile16_col_offset(int row, int col) {
  return (col >> 4) * kLmElems + row * kChunk + (col & (kChunk - 1));
}

__device__ __forceinline__ int tile16_col_block_offset(int col_block) {
  return col_block * kLmElems;
}

__device__ __forceinline__ int u_tile16_block_offset(int col_block) {
  return col_block * kChunk * kUTileStride;
}

__device__ __forceinline__ int state_tile16_offset(int row, int col) {
  return ((row >> 4) * (kD / kChunk) + (col >> 4)) * kStateTileElems +
      (row & (kChunk - 1)) * kStateTileStride + (col & (kChunk - 1));
}

__device__ __forceinline__ int state_tile16_block_offset(int row_block, int col_block) {
  return (row_block * (kD / kChunk) + col_block) * kStateTileElems;
}

__device__ __forceinline__ int state_tile16_split_offset(int local_row, int col) {
  return ((local_row >> 4) * (kD / kChunk) + (col >> 4)) * kStateTileElems +
      (local_row & (kChunk - 1)) * kStateTileStride + (col & (kChunk - 1));
}

__device__ __forceinline__ int state_tile16_split_block_offset(
    int local_row_block,
    int col_block) {
  return (local_row_block * (kD / kChunk) + col_block) * kStateTileElems;
}

template <bool CompactState>
__device__ __forceinline__ int selected_state_tile16_offset(int row, int col) {
  if constexpr (CompactState) {
    return ((row >> 4) * (kD / kChunk) + (col >> 4)) * kCompactStateTileElems +
        inter16_offset(row & (kChunk - 1), col & (kChunk - 1));
  }
  return state_tile16_offset(row, col);
}

template <bool CompactState>
__device__ __forceinline__ int selected_state_tile16_block_offset(
    int row_block,
    int col_block) {
  if constexpr (CompactState) {
    return (row_block * (kD / kChunk) + col_block) * kCompactStateTileElems;
  }
  return state_tile16_block_offset(row_block, col_block);
}

template <bool CompactState>
__device__ __forceinline__ int selected_state_tile16_inner_offset(int row, int col) {
  if constexpr (CompactState) {
    return inter16_offset(row, col);
  }
  return row * kStateTileStride + col;
}

template <bool CompactState>
__device__ __forceinline__ void load_selected_state_m16n16_a_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int lane) {
  if constexpr (CompactState) {
    load_inter_m16n16_a_addr(dst, base_addr, 0, lane);
  } else {
    load_rowmajor_m16n16_a_addr(dst, base_addr, kStateTileStride, lane);
  }
}

template <bool CompactState>
__device__ __forceinline__ void load_selected_state_transposed_m16n16_b_addr(
    uint32_t (&dst)[4],
    uint32_t base_addr,
    int lane) {
  if constexpr (CompactState) {
    load_inter_m16n16_a_addr(dst, base_addr, 0, lane);
  } else {
    load_rowmajor_transposed_m16n16_b_addr(dst, base_addr, kStateTileStride, lane);
  }
}

__device__ __forceinline__ void mma_prepare_l_mqk_16x16(
    __nv_bfloat16 const* __restrict__ kd,
    __nv_bfloat16 const* __restrict__ qd,
    __nv_bfloat16 const* __restrict__ k_inv,
    float* __restrict__ l_tmp,
    __nv_bfloat16* __restrict__ mqk,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp > 1) {
    return;
  }

  uint32_t a[4];
  uint32_t b[4];
  float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  __nv_bfloat16 const* src = warp == 0 ? kd : qd;

#pragma unroll
  for (int k0 = 0; k0 < kD; k0 += 16) {
    load_rowmajor_m16n16_a(a, src + k0, kPrepStride, lane);
    load_rowmajor_transposed_m16n16_b(b, k_inv + k0, kPrepStride, lane);
    mma_m16n8k16_bf16(c0, a, b[0], b[2]);
    mma_m16n8k16_bf16(c1, a, b[1], b[3]);
  }

  int row0 = lane >> 2;
  int col_pair = (lane & 3) << 1;
  if (warp == 0) {
    l_tmp[row0 * kChunk + col_pair] = c0[0];
    l_tmp[row0 * kChunk + col_pair + 1] = c0[1];
    l_tmp[(row0 + 8) * kChunk + col_pair] = c0[2];
    l_tmp[(row0 + 8) * kChunk + col_pair + 1] = c0[3];
    l_tmp[row0 * kChunk + col_pair + 8] = c1[0];
    l_tmp[row0 * kChunk + col_pair + 9] = c1[1];
    l_tmp[(row0 + 8) * kChunk + col_pair + 8] = c1[2];
    l_tmp[(row0 + 8) * kChunk + col_pair + 9] = c1[3];
  } else {
    mqk[row0 * kChunk + col_pair] =
        (row0 < col_pair) ? f32_to_bf16(0.0f) : f32_to_bf16(c0[0]);
    mqk[row0 * kChunk + col_pair + 1] =
        (row0 < col_pair + 1) ? f32_to_bf16(0.0f) : f32_to_bf16(c0[1]);
    mqk[(row0 + 8) * kChunk + col_pair] =
        (row0 + 8 < col_pair) ? f32_to_bf16(0.0f) : f32_to_bf16(c0[2]);
    mqk[(row0 + 8) * kChunk + col_pair + 1] =
        (row0 + 8 < col_pair + 1) ? f32_to_bf16(0.0f) : f32_to_bf16(c0[3]);
    mqk[row0 * kChunk + col_pair + 8] =
        (row0 < col_pair + 8) ? f32_to_bf16(0.0f) : f32_to_bf16(c1[0]);
    mqk[row0 * kChunk + col_pair + 9] =
        (row0 < col_pair + 9) ? f32_to_bf16(0.0f) : f32_to_bf16(c1[1]);
    mqk[(row0 + 8) * kChunk + col_pair + 8] =
        (row0 + 8 < col_pair + 8) ? f32_to_bf16(0.0f) : f32_to_bf16(c1[2]);
    mqk[(row0 + 8) * kChunk + col_pair + 9] =
        (row0 + 8 < col_pair + 9) ? f32_to_bf16(0.0f) : f32_to_bf16(c1[3]);
  }
}

__device__ __forceinline__ void mma_half_matmul_16x16(
    __half const* __restrict__ a_ptr,
    __half const* __restrict__ b_ptr,
    __half* __restrict__ c_ptr,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp != 0) {
    return;
  }

  uint32_t a[4];
  uint32_t b[4];
  uint32_t c0[2] = {0u, 0u};
  uint32_t c1[2] = {0u, 0u};
  load_rowmajor_m16n16_a(a, reinterpret_cast<__nv_bfloat16 const*>(a_ptr), kChunk, lane);
  load_rowmajor_m16n16_b(b, reinterpret_cast<__nv_bfloat16 const*>(b_ptr), kChunk, lane);
  mma_m16n8k16_f16(c0, a, b[0], b[1]);
  mma_m16n8k16_f16(c1, a, b[2], b[3]);

  int row0 = lane >> 2;
  int col_pair = (lane & 3) << 1;
  *reinterpret_cast<uint32_t*>(c_ptr + row0 * kChunk + col_pair) = c0[0];
  *reinterpret_cast<uint32_t*>(c_ptr + (row0 + 8) * kChunk + col_pair) = c0[1];
  *reinterpret_cast<uint32_t*>(c_ptr + row0 * kChunk + col_pair + 8) = c1[0];
  *reinterpret_cast<uint32_t*>(c_ptr + (row0 + 8) * kChunk + col_pair + 8) = c1[1];
}

template <bool FullTile, int VStageStride = kVStageStride, bool CompactState = false>
__device__ __forceinline__ void mma_recurrence_output_tile_16x128(
    uint32_t kd_addr,
    uint32_t qd_addr,
    uint32_t state_addr,
    uint32_t v_addr,
    __nv_bfloat16 const* __restrict__ beta_act,
    uint32_t inv_addr,
    uint32_t mqk_addr,
    __nv_bfloat16* __restrict__ u_tile,
    uint32_t u_tile_addr,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out_tile,
    bool store_out_to_smem,
    int t0,
    int h_count,
    int head,
    int actual_len,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 8) {
    return;
  }
  int col_block = warp;
  int col0 = col_block * kChunk;

  uint32_t a_k[4];
  uint32_t a_q[4];
  uint32_t b_st[4];
  float k_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float k_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float q_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float q_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int k0 = 0; k0 < kD; k0 += 16) {
    int k_block = k0 >> 4;
    load_selected_state_transposed_m16n16_b_addr<CompactState>(
        b_st,
        state_addr + uint32_t(selected_state_tile16_block_offset<CompactState>(col_block, k_block) * sizeof(__nv_bfloat16)),
        lane);
    load_inter_m16n16_a_addr(a_k, kd_addr, k_block, lane);
    load_inter_m16n16_a_addr(a_q, qd_addr, k_block, lane);
    mma_m16n8k16_bf16(k_c0, a_k, b_st[0], b_st[2]);
    mma_m16n8k16_bf16(k_c1, a_k, b_st[1], b_st[3]);
    mma_m16n8k16_bf16(q_c0, a_q, b_st[0], b_st[2]);
    mma_m16n8k16_bf16(q_c1, a_q, b_st[1], b_st[3]);
  }

  int u_block_off = u_tile16_block_offset(col_block);
  __nv_bfloat16* u_block = u_tile + u_block_off;
  int row0 = lane >> 2;
  int col_pair = (lane & 3) << 1;
  int col = col0 + col_pair;
  int u_idx_top = row0 * kUTileStride + col_pair;
  int u_idx_bottom = (row0 + 8) * kUTileStride + col_pair;
  int u_idx_top_hi = u_idx_top + 8;
  int u_idx_bottom_hi = u_idx_bottom + 8;

  uint32_t v_frag[4];
  load_rowmajor_m16n16_a_addr(
      v_frag,
      v_addr + uint32_t(col0 * sizeof(__nv_bfloat16)),
      VStageStride,
      lane);

  __nv_bfloat162 beta_top = make_bfloat162(beta_act[row0], beta_act[row0]);
  bf162_store(
      u_block + u_idx_top,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[0]),
              __floats2bfloat162_rn(k_c0[0], k_c0[1])),
          beta_top));
  bf162_store(
      u_block + u_idx_top_hi,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[2]),
              __floats2bfloat162_rn(k_c1[0], k_c1[1])),
          beta_top));
  __nv_bfloat162 beta_bottom =
      make_bfloat162(beta_act[row0 + 8], beta_act[row0 + 8]);
  bf162_store(
      u_block + u_idx_bottom,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[1]),
              __floats2bfloat162_rn(k_c0[2], k_c0[3])),
          beta_bottom));
  bf162_store(
      u_block + u_idx_bottom_hi,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[3]),
              __floats2bfloat162_rn(k_c1[2], k_c1[3])),
          beta_bottom));

  uint32_t a[4];
  uint32_t b[4];
  float inv_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float inv_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t u_addr = u_tile_addr + uint32_t(u_block_off * sizeof(__nv_bfloat16));
  load_inter_m16n16_a_addr(a, inv_addr, 0, lane);
  load_rowmajor_m16n16_b_addr(b, u_addr, kUTileStride, lane);
  mma_m16n8k16_bf16(inv_c0, a, b[0], b[1]);
  mma_m16n8k16_bf16(inv_c1, a, b[2], b[3]);
  load_inter_m16n16_a_addr(a, mqk_addr, 0, lane);
  bf162_store(u_block + u_idx_top, __floats2bfloat162_rn(inv_c0[0], inv_c0[1]));
  bf162_store(
      u_block + u_idx_top_hi, __floats2bfloat162_rn(inv_c1[0], inv_c1[1]));
  bf162_store(
      u_block + u_idx_bottom, __floats2bfloat162_rn(inv_c0[2], inv_c0[3]));
  bf162_store(
      u_block + u_idx_bottom_hi, __floats2bfloat162_rn(inv_c1[2], inv_c1[3]));

  float out_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float out_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  load_rowmajor_m16n16_b_addr(b, u_addr, kUTileStride, lane);
  mma_m16n8k16_bf16(out_c0, a, b[0], b[1]);
  mma_m16n8k16_bf16(out_c1, a, b[2], b[3]);

  __nv_bfloat162 qs_top = __floats2bfloat162_rn(q_c0[0], q_c0[1]);
  __nv_bfloat162 qs_bottom = __floats2bfloat162_rn(q_c0[2], q_c0[3]);

  __nv_bfloat162 top =
      __hadd2(qs_top, __floats2bfloat162_rn(out_c0[0], out_c0[1]));
  __nv_bfloat162 bottom =
      __hadd2(qs_bottom, __floats2bfloat162_rn(out_c0[2], out_c0[3]));
  if (kUseTmaOut && store_out_to_smem) {
    bf162_store(out_tile + row0 * kD + col, top);
    bf162_store(out_tile + (row0 + 8) * kD + col, bottom);
  } else if constexpr (FullTile) {
    int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col;
    bf162_store(out + dst, top);
  } else {
    if (actual_len == kChunk) {
      int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col;
      bf162_store(out + dst, top);
      dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col;
      bf162_store(out + dst, bottom);
    } else {
      if (row0 < actual_len) {
        int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col;
        bf162_store(out + dst, top);
      }
      if (row0 + 8 < actual_len) {
        int64_t dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col;
        bf162_store(out + dst, bottom);
      }
    }
  }

  int col_hi = col + 8;
  __nv_bfloat162 qs_top_hi = __floats2bfloat162_rn(q_c1[0], q_c1[1]);
  __nv_bfloat162 qs_bottom_hi = __floats2bfloat162_rn(q_c1[2], q_c1[3]);
  __nv_bfloat162 top_hi =
      __hadd2(qs_top_hi, __floats2bfloat162_rn(out_c1[0], out_c1[1]));
  __nv_bfloat162 bottom_hi =
      __hadd2(qs_bottom_hi, __floats2bfloat162_rn(out_c1[2], out_c1[3]));
  if (kUseTmaOut && store_out_to_smem) {
    bf162_store(out_tile + row0 * kD + col_hi, top_hi);
    bf162_store(out_tile + (row0 + 8) * kD + col_hi, bottom_hi);
  } else if constexpr (FullTile) {
    int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col_hi;
    bf162_store(out + dst, top_hi);
    dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col;
    bf162_store(out + dst, bottom);
    dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col_hi;
    bf162_store(out + dst, bottom_hi);
  } else {
    if (actual_len == kChunk) {
      int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col_hi;
      bf162_store(out + dst, top_hi);
      dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col_hi;
      bf162_store(out + dst, bottom_hi);
    } else {
      if (row0 < actual_len) {
        int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col_hi;
        bf162_store(out + dst, top_hi);
      }
      if (row0 + 8 < actual_len) {
        int64_t dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col_hi;
        bf162_store(out + dst, bottom_hi);
      }
    }
  }
}

template <bool FullTile>
__device__ __forceinline__ void store_recurrence_output_fragment(
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out_tile,
    bool store_out_to_smem,
    int t0,
    int h_count,
    int head,
    int actual_len,
    int row0,
    int col,
    __nv_bfloat162 top,
    __nv_bfloat162 bottom,
    __nv_bfloat162 top_hi,
    __nv_bfloat162 bottom_hi) {
  int col_hi = col + 8;
  if (kUseTmaOut && store_out_to_smem) {
    bf162_store(out_tile + row0 * kD + col, top);
    bf162_store(out_tile + (row0 + 8) * kD + col, bottom);
    bf162_store(out_tile + row0 * kD + col_hi, top_hi);
    bf162_store(out_tile + (row0 + 8) * kD + col_hi, bottom_hi);
  } else if constexpr (FullTile) {
    int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col;
    bf162_store(out + dst, top);
    dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col;
    bf162_store(out + dst, bottom);
    dst = (int64_t(t0 + row0) * h_count + head) * kD + col_hi;
    bf162_store(out + dst, top_hi);
    dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col_hi;
    bf162_store(out + dst, bottom_hi);
  } else {
    if (row0 < actual_len) {
      int64_t dst = (int64_t(t0 + row0) * h_count + head) * kD + col;
      bf162_store(out + dst, top);
      dst = (int64_t(t0 + row0) * h_count + head) * kD + col_hi;
      bf162_store(out + dst, top_hi);
    }
    if (row0 + 8 < actual_len) {
      int64_t dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col;
      bf162_store(out + dst, bottom);
      dst = (int64_t(t0 + row0 + 8) * h_count + head) * kD + col_hi;
      bf162_store(out + dst, bottom_hi);
    }
  }
}

template <bool FullTile, int FixedSplits, int VStageStride = kVStageStride>
__device__ __forceinline__ void mma_recurrence_output_tile_16x128_split(
    uint32_t kd_addr,
    uint32_t qd_addr,
    uint32_t state_addr,
    uint32_t v_addr,
    __nv_bfloat16 const* __restrict__ beta_act,
    uint32_t inv_addr,
    uint32_t mqk_addr,
    __nv_bfloat16* __restrict__ u_tile,
    uint32_t u_tile_addr,
    __nv_bfloat16* __restrict__ out,
    int t0,
    int h_count,
    int head,
    int tid,
    int row_block_begin) {
  static_assert(kStateRowBlocks % FixedSplits == 0, "fixed split must divide state rows");
  constexpr int kStateRowBlocksPerSplit = kStateRowBlocks / FixedSplits;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= kStateRowBlocksPerSplit) {
    return;
  }
  int local_col_block = warp;
  int col_block = row_block_begin + local_col_block;
  int col0 = col_block * kChunk;

  uint32_t a_k[4];
  uint32_t a_q[4];
  uint32_t b_st[4];
  float k_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float k_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float q_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float q_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int k0 = 0; k0 < kD; k0 += 16) {
    int k_block = k0 >> 4;
    load_rowmajor_transposed_m16n16_b_addr(
        b_st,
        state_addr + uint32_t(state_tile16_split_block_offset(local_col_block, k_block) *
                              sizeof(__nv_bfloat16)),
        kStateTileStride,
        lane);
    load_inter_m16n16_a_addr(a_k, kd_addr, k_block, lane);
    load_inter_m16n16_a_addr(a_q, qd_addr, k_block, lane);
    mma_m16n8k16_bf16(k_c0, a_k, b_st[0], b_st[2]);
    mma_m16n8k16_bf16(k_c1, a_k, b_st[1], b_st[3]);
    mma_m16n8k16_bf16(q_c0, a_q, b_st[0], b_st[2]);
    mma_m16n8k16_bf16(q_c1, a_q, b_st[1], b_st[3]);
  }

  int u_block_off = u_tile16_block_offset(col_block);
  __nv_bfloat16* u_block = u_tile + u_block_off;
  int row0 = lane >> 2;
  int col_pair = (lane & 3) << 1;
  int col = col0 + col_pair;
  int u_idx_top = row0 * kUTileStride + col_pair;
  int u_idx_bottom = (row0 + 8) * kUTileStride + col_pair;
  int u_idx_top_hi = u_idx_top + 8;
  int u_idx_bottom_hi = u_idx_bottom + 8;

  uint32_t v_frag[4];
  load_rowmajor_m16n16_a_addr(
      v_frag,
      v_addr + uint32_t(col0 * sizeof(__nv_bfloat16)),
      VStageStride,
      lane);

  __nv_bfloat162 beta_top = make_bfloat162(beta_act[row0], beta_act[row0]);
  __nv_bfloat162 beta_bottom =
      make_bfloat162(beta_act[row0 + 8], beta_act[row0 + 8]);
  bf162_store(
      u_block + u_idx_top,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[0]),
              __floats2bfloat162_rn(k_c0[0], k_c0[1])),
          beta_top));
  bf162_store(
      u_block + u_idx_top_hi,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[2]),
              __floats2bfloat162_rn(k_c1[0], k_c1[1])),
          beta_top));
  bf162_store(
      u_block + u_idx_bottom,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[1]),
              __floats2bfloat162_rn(k_c0[2], k_c0[3])),
          beta_bottom));
  bf162_store(
      u_block + u_idx_bottom_hi,
      __hmul2(
          __hsub2(
              bf162_from_u32(v_frag[3]),
              __floats2bfloat162_rn(k_c1[2], k_c1[3])),
          beta_bottom));

  uint32_t a[4];
  uint32_t b[4];
  float inv_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float inv_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t u_addr = u_tile_addr + uint32_t(u_block_off * sizeof(__nv_bfloat16));
  load_inter_m16n16_a_addr(a, inv_addr, 0, lane);
  load_rowmajor_m16n16_b_addr(b, u_addr, kUTileStride, lane);
  mma_m16n8k16_bf16(inv_c0, a, b[0], b[1]);
  mma_m16n8k16_bf16(inv_c1, a, b[2], b[3]);
  bf162_store(u_block + u_idx_top, __floats2bfloat162_rn(inv_c0[0], inv_c0[1]));
  bf162_store(
      u_block + u_idx_top_hi, __floats2bfloat162_rn(inv_c1[0], inv_c1[1]));
  bf162_store(
      u_block + u_idx_bottom, __floats2bfloat162_rn(inv_c0[2], inv_c0[3]));
  bf162_store(
      u_block + u_idx_bottom_hi, __floats2bfloat162_rn(inv_c1[2], inv_c1[3]));

  float out_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float out_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  load_inter_m16n16_a_addr(a, mqk_addr, 0, lane);
  load_rowmajor_m16n16_b_addr(b, u_addr, kUTileStride, lane);
  mma_m16n8k16_bf16(out_c0, a, b[0], b[1]);
  mma_m16n8k16_bf16(out_c1, a, b[2], b[3]);

  __nv_bfloat162 top = __hadd2(
      __floats2bfloat162_rn(q_c0[0], q_c0[1]),
      __floats2bfloat162_rn(out_c0[0], out_c0[1]));
  __nv_bfloat162 bottom = __hadd2(
      __floats2bfloat162_rn(q_c0[2], q_c0[3]),
      __floats2bfloat162_rn(out_c0[2], out_c0[3]));
  __nv_bfloat162 top_hi = __hadd2(
      __floats2bfloat162_rn(q_c1[0], q_c1[1]),
      __floats2bfloat162_rn(out_c1[0], out_c1[1]));
  __nv_bfloat162 bottom_hi = __hadd2(
      __floats2bfloat162_rn(q_c1[2], q_c1[3]),
      __floats2bfloat162_rn(out_c1[2], out_c1[3]));
  store_recurrence_output_fragment<FullTile>(
      out,
      nullptr,
      false,
      t0,
      h_count,
      head,
      kChunk,
      row0,
      col,
      top,
      bottom,
      top_hi,
      bottom_hi);
}

template <bool FullTile, int VStageStride = kVStageStride, bool CompactState = false>
__device__ __forceinline__ void mma_recurrence_output_tile_16x128_dualcol(
    uint32_t kd_addr,
    uint32_t qd_addr,
    uint32_t state_addr,
    uint32_t v_addr,
    __nv_bfloat16 const* __restrict__ beta_act,
    uint32_t inv_addr,
    uint32_t mqk_addr,
    __nv_bfloat16* __restrict__ u_tile,
    uint32_t u_tile_addr,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out_tile,
    bool store_out_to_smem,
    int t0,
    int h_count,
    int head,
    int actual_len,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 4) {
    return;
  }
  int base_col_block = warp << 1;

  uint32_t a_k[4];
  uint32_t a_q[4];
  uint32_t b_st[4];
  float k_c0[2][4] = {};
  float k_c1[2][4] = {};
  float q_c0[2][4] = {};
  float q_c1[2][4] = {};

#pragma unroll
  for (int k0 = 0; k0 < kD; k0 += 16) {
    int k_block = k0 >> 4;
    load_inter_m16n16_a_addr(a_k, kd_addr, k_block, lane);
    load_inter_m16n16_a_addr(a_q, qd_addr, k_block, lane);
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      int col_block = base_col_block + bi;
      load_selected_state_transposed_m16n16_b_addr<CompactState>(
          b_st,
          state_addr + uint32_t(selected_state_tile16_block_offset<CompactState>(col_block, k_block) *
                                sizeof(__nv_bfloat16)),
          lane);
      mma_m16n8k16_bf16(k_c0[bi], a_k, b_st[0], b_st[2]);
      mma_m16n8k16_bf16(k_c1[bi], a_k, b_st[1], b_st[3]);
      mma_m16n8k16_bf16(q_c0[bi], a_q, b_st[0], b_st[2]);
      mma_m16n8k16_bf16(q_c1[bi], a_q, b_st[1], b_st[3]);
    }
  }

  int row0 = lane >> 2;
  int col_pair = (lane & 3) << 1;
  int u_idx_top = row0 * kUTileStride + col_pair;
  int u_idx_bottom = (row0 + 8) * kUTileStride + col_pair;
  int u_idx_top_hi = u_idx_top + 8;
  int u_idx_bottom_hi = u_idx_bottom + 8;
  __nv_bfloat162 beta_top = make_bfloat162(beta_act[row0], beta_act[row0]);
  __nv_bfloat162 beta_bottom =
      make_bfloat162(beta_act[row0 + 8], beta_act[row0 + 8]);

#pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    int col_block = base_col_block + bi;
    int col0 = col_block * kChunk;
    int u_block_off = u_tile16_block_offset(col_block);
    __nv_bfloat16* u_block = u_tile + u_block_off;
    uint32_t v_frag[4];
    load_rowmajor_m16n16_a_addr(
        v_frag,
        v_addr + uint32_t(col0 * sizeof(__nv_bfloat16)),
        VStageStride,
        lane);
    bf162_store(
        u_block + u_idx_top,
        __hmul2(
            __hsub2(
                bf162_from_u32(v_frag[0]),
                __floats2bfloat162_rn(k_c0[bi][0], k_c0[bi][1])),
            beta_top));
    bf162_store(
        u_block + u_idx_top_hi,
        __hmul2(
            __hsub2(
                bf162_from_u32(v_frag[2]),
                __floats2bfloat162_rn(k_c1[bi][0], k_c1[bi][1])),
            beta_top));
    bf162_store(
        u_block + u_idx_bottom,
        __hmul2(
            __hsub2(
                bf162_from_u32(v_frag[1]),
                __floats2bfloat162_rn(k_c0[bi][2], k_c0[bi][3])),
            beta_bottom));
    bf162_store(
        u_block + u_idx_bottom_hi,
        __hmul2(
            __hsub2(
                bf162_from_u32(v_frag[3]),
                __floats2bfloat162_rn(k_c1[bi][2], k_c1[bi][3])),
            beta_bottom));
  }

  uint32_t a[4];
  load_inter_m16n16_a_addr(a, inv_addr, 0, lane);
#pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    int col_block = base_col_block + bi;
    int u_block_off = u_tile16_block_offset(col_block);
    __nv_bfloat16* u_block = u_tile + u_block_off;
    uint32_t u_addr = u_tile_addr + uint32_t(u_block_off * sizeof(__nv_bfloat16));
    uint32_t b[4];
    float inv_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float inv_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load_rowmajor_m16n16_b_addr(b, u_addr, kUTileStride, lane);
    mma_m16n8k16_bf16(inv_c0, a, b[0], b[1]);
    mma_m16n8k16_bf16(inv_c1, a, b[2], b[3]);
    bf162_store(u_block + u_idx_top, __floats2bfloat162_rn(inv_c0[0], inv_c0[1]));
    bf162_store(
        u_block + u_idx_top_hi, __floats2bfloat162_rn(inv_c1[0], inv_c1[1]));
    bf162_store(
        u_block + u_idx_bottom, __floats2bfloat162_rn(inv_c0[2], inv_c0[3]));
    bf162_store(
        u_block + u_idx_bottom_hi, __floats2bfloat162_rn(inv_c1[2], inv_c1[3]));
  }

  load_inter_m16n16_a_addr(a, mqk_addr, 0, lane);
#pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    int col_block = base_col_block + bi;
    int col0 = col_block * kChunk;
    int col = col0 + col_pair;
    int u_block_off = u_tile16_block_offset(col_block);
    uint32_t u_addr = u_tile_addr + uint32_t(u_block_off * sizeof(__nv_bfloat16));
    uint32_t b[4];
    float out_c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float out_c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    load_rowmajor_m16n16_b_addr(b, u_addr, kUTileStride, lane);
    mma_m16n8k16_bf16(out_c0, a, b[0], b[1]);
    mma_m16n8k16_bf16(out_c1, a, b[2], b[3]);
    __nv_bfloat162 top = __hadd2(
        __floats2bfloat162_rn(q_c0[bi][0], q_c0[bi][1]),
        __floats2bfloat162_rn(out_c0[0], out_c0[1]));
    __nv_bfloat162 bottom = __hadd2(
        __floats2bfloat162_rn(q_c0[bi][2], q_c0[bi][3]),
        __floats2bfloat162_rn(out_c0[2], out_c0[3]));
    __nv_bfloat162 top_hi = __hadd2(
        __floats2bfloat162_rn(q_c1[bi][0], q_c1[bi][1]),
        __floats2bfloat162_rn(out_c1[0], out_c1[1]));
    __nv_bfloat162 bottom_hi = __hadd2(
        __floats2bfloat162_rn(q_c1[bi][2], q_c1[bi][3]),
        __floats2bfloat162_rn(out_c1[2], out_c1[3]));
    store_recurrence_output_fragment<FullTile>(
        out,
        out_tile,
        store_out_to_smem,
        t0,
        h_count,
        head,
        actual_len,
        row0,
        col,
        top,
        bottom,
        top_hi,
        bottom_hi);
  }
}

__device__ __forceinline__ void mma_update_state_128x128(
    __nv_bfloat16* __restrict__ state,
    uint32_t state_addr,
    uint32_t kr_addr,
    uint32_t u_addr,
    __nv_bfloat16 const* __restrict__ gt,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 8) {
    return;
  }
  int col_block = warp;
  int col0 = col_block * kChunk;

  uint32_t a[4];
  uint32_t b[4];
  uint32_t kr_block_addr =
      kr_addr + uint32_t(tile16_col_block_offset(col_block) * sizeof(__nv_bfloat16));
  load_rowmajor_m16n16_b_addr(b, kr_block_addr, kChunk, lane);
  int col_pair = (lane & 3) << 1;
  int col = col0 + col_pair;
  int col_hi = col + 8;
  __nv_bfloat162 gt_lo = bf162_load(gt + col);
  __nv_bfloat162 gt_hi = bf162_load(gt + col_hi);
  load_rowmajor_transposed_m16n16_a_addr(
      a,
      u_addr,
      kUTileStride,
      lane);

#pragma unroll
  for (int row0 = 0; row0 < kD; row0 += 16) {
    int row_block = row0 >> 4;
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t next_a[4];
    if (row0 + 16 < kD) {
      load_rowmajor_transposed_m16n16_a_addr(
          next_a,
          u_addr + uint32_t(u_tile16_block_offset(row_block + 1) * sizeof(__nv_bfloat16)),
          kUTileStride,
          lane);
    }
    uint32_t state_frag[4];
    int state_block_off = state_tile16_block_offset(row_block, col_block);
    __nv_bfloat16* state_block = state + state_block_off;
    load_rowmajor_m16n16_a_addr(
        state_frag,
        state_addr + uint32_t(state_block_off * sizeof(__nv_bfloat16)),
        kStateTileStride,
        lane);
    mma_m16n8k16_bf16(c0, a, b[0], b[1]);
    mma_m16n8k16_bf16(c1, a, b[2], b[3]);

    __nv_bfloat162 updated = __hadd2(
        __hmul2(bf162_from_u32(state_frag[0]), gt_lo),
        __floats2bfloat162_rn(c0[0], c0[1]));

    __nv_bfloat162 updated_bottom = __hadd2(
        __hmul2(bf162_from_u32(state_frag[1]), gt_lo),
        __floats2bfloat162_rn(c0[2], c0[3]));

    __nv_bfloat162 updated_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[2]), gt_hi),
        __floats2bfloat162_rn(c1[0], c1[1]));

    __nv_bfloat162 updated_bottom_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[3]), gt_hi),
        __floats2bfloat162_rn(c1[2], c1[3]));

    int local_row = lane >> 2;
    int state_idx_top = local_row * kStateTileStride + col_pair;
    int state_idx_bottom = (local_row + 8) * kStateTileStride + col_pair;
    bf162_store(state_block + state_idx_top, updated);
    bf162_store(state_block + state_idx_bottom, updated_bottom);
    bf162_store(state_block + state_idx_top + 8, updated_hi);
    bf162_store(state_block + state_idx_bottom + 8, updated_bottom_hi);
    if (row0 + 16 < kD) {
      a[0] = next_a[0];
      a[1] = next_a[1];
      a[2] = next_a[2];
      a[3] = next_a[3];
    }
  }
}

__device__ __forceinline__ void mma_update_state_128x128_rowwise(
    __nv_bfloat16* __restrict__ state,
    uint32_t state_addr,
    uint32_t kr_addr,
    uint32_t u_addr,
    __nv_bfloat16 const* __restrict__ gt,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 8) {
    return;
  }
  int row_block = warp;
  uint32_t a[4];
  uint32_t u_block_addr =
      u_addr + uint32_t(u_tile16_block_offset(row_block) * sizeof(__nv_bfloat16));
  load_rowmajor_transposed_m16n16_a_addr(a, u_block_addr, kUTileStride, lane);

  int col_pair = (lane & 3) << 1;
#pragma unroll
  for (int col_block = 0; col_block < (kD / kChunk); ++col_block) {
    int col0 = col_block * kChunk;
    int col = col0 + col_pair;
    int col_hi = col + 8;
    uint32_t b[4];
    uint32_t kr_block_addr =
        kr_addr + uint32_t(tile16_col_block_offset(col_block) * sizeof(__nv_bfloat16));
    load_rowmajor_m16n16_b_addr(b, kr_block_addr, kChunk, lane);

    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t state_frag[4];
    int state_block_off = state_tile16_block_offset(row_block, col_block);
    __nv_bfloat16* state_block = state + state_block_off;
    load_rowmajor_m16n16_a_addr(
        state_frag,
        state_addr + uint32_t(state_block_off * sizeof(__nv_bfloat16)),
        kStateTileStride,
        lane);
    mma_m16n8k16_bf16(c0, a, b[0], b[1]);
    mma_m16n8k16_bf16(c1, a, b[2], b[3]);

    __nv_bfloat162 gt_lo = bf162_load(gt + col);
    __nv_bfloat162 gt_hi = bf162_load(gt + col_hi);
    __nv_bfloat162 updated = __hadd2(
        __hmul2(bf162_from_u32(state_frag[0]), gt_lo),
        __floats2bfloat162_rn(c0[0], c0[1]));
    __nv_bfloat162 updated_bottom = __hadd2(
        __hmul2(bf162_from_u32(state_frag[1]), gt_lo),
        __floats2bfloat162_rn(c0[2], c0[3]));
    __nv_bfloat162 updated_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[2]), gt_hi),
        __floats2bfloat162_rn(c1[0], c1[1]));
    __nv_bfloat162 updated_bottom_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[3]), gt_hi),
        __floats2bfloat162_rn(c1[2], c1[3]));

    int local_row = lane >> 2;
    int state_idx_top = local_row * kStateTileStride + col_pair;
    int state_idx_bottom = (local_row + 8) * kStateTileStride + col_pair;
    bf162_store(state_block + state_idx_top, updated);
    bf162_store(state_block + state_idx_bottom, updated_bottom);
    bf162_store(state_block + state_idx_top + 8, updated_hi);
    bf162_store(state_block + state_idx_bottom + 8, updated_bottom_hi);
  }
}

__device__ __forceinline__ void preload_update_state_inputs_128x128(
    uint32_t (&b)[4],
    __nv_bfloat162& gt_lo,
    __nv_bfloat162& gt_hi,
    uint32_t kr_addr,
    __nv_bfloat16 const* __restrict__ gt,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 8) {
    return;
  }
  int col_block = warp;
  int col0 = col_block * kChunk;
  uint32_t kr_block_addr =
      kr_addr + uint32_t(tile16_col_block_offset(col_block) * sizeof(__nv_bfloat16));
  load_rowmajor_m16n16_b_addr(b, kr_block_addr, kChunk, lane);
  int col_pair = (lane & 3) << 1;
  int col = col0 + col_pair;
  gt_lo = bf162_load(gt + col);
  gt_hi = bf162_load(gt + col + 8);
}

template <bool CompactState = false>
__device__ __forceinline__ void mma_update_state_128x128_preloaded(
    __nv_bfloat16* __restrict__ state,
    uint32_t state_addr,
    uint32_t u_addr,
    uint32_t const (&b)[4],
    __nv_bfloat162 gt_lo,
    __nv_bfloat162 gt_hi,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 8) {
    return;
  }
  int col_block = warp;

  uint32_t a[4];
  int col_pair = (lane & 3) << 1;
  load_rowmajor_transposed_m16n16_a_addr(
      a,
      u_addr,
      kUTileStride,
      lane);

#pragma unroll
  for (int row0 = 0; row0 < kD; row0 += 16) {
    int row_block = row0 >> 4;
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t next_a[4];
    if (row0 + 16 < kD) {
      load_rowmajor_transposed_m16n16_a_addr(
          next_a,
          u_addr + uint32_t(u_tile16_block_offset(row_block + 1) * sizeof(__nv_bfloat16)),
          kUTileStride,
          lane);
    }
    uint32_t state_frag[4];
    int state_block_off = selected_state_tile16_block_offset<CompactState>(row_block, col_block);
    __nv_bfloat16* state_block = state + state_block_off;
    load_selected_state_m16n16_a_addr<CompactState>(
        state_frag,
        state_addr + uint32_t(state_block_off * sizeof(__nv_bfloat16)),
        lane);
    mma_m16n8k16_bf16(c0, a, b[0], b[1]);
    mma_m16n8k16_bf16(c1, a, b[2], b[3]);

    __nv_bfloat162 updated = __hadd2(
        __hmul2(bf162_from_u32(state_frag[0]), gt_lo),
        __floats2bfloat162_rn(c0[0], c0[1]));

    __nv_bfloat162 updated_bottom = __hadd2(
        __hmul2(bf162_from_u32(state_frag[1]), gt_lo),
        __floats2bfloat162_rn(c0[2], c0[3]));

    __nv_bfloat162 updated_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[2]), gt_hi),
        __floats2bfloat162_rn(c1[0], c1[1]));

    __nv_bfloat162 updated_bottom_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[3]), gt_hi),
        __floats2bfloat162_rn(c1[2], c1[3]));

    int local_row = lane >> 2;
    int state_idx_top = selected_state_tile16_inner_offset<CompactState>(local_row, col_pair);
    int state_idx_bottom = selected_state_tile16_inner_offset<CompactState>(local_row + 8, col_pair);
    int state_idx_top_hi = selected_state_tile16_inner_offset<CompactState>(local_row, col_pair + 8);
    int state_idx_bottom_hi = selected_state_tile16_inner_offset<CompactState>(local_row + 8, col_pair + 8);
    bf162_store(state_block + state_idx_top, updated);
    bf162_store(state_block + state_idx_bottom, updated_bottom);
    bf162_store(state_block + state_idx_top_hi, updated_hi);
    bf162_store(state_block + state_idx_bottom_hi, updated_bottom_hi);
    if (row0 + 16 < kD) {
      a[0] = next_a[0];
      a[1] = next_a[1];
      a[2] = next_a[2];
      a[3] = next_a[3];
    }
  }
}

template <int FixedSplits>
__device__ __forceinline__ void mma_update_state_128x128_split_preloaded(
    __nv_bfloat16* __restrict__ state,
    uint32_t state_addr,
    uint32_t u_addr,
    uint32_t const (&b)[4],
    __nv_bfloat162 gt_lo,
    __nv_bfloat162 gt_hi,
    int tid,
    int row_block_begin) {
  static_assert(kStateRowBlocks % FixedSplits == 0, "fixed split must divide state rows");
  constexpr int kStateRowBlocksPerSplit = kStateRowBlocks / FixedSplits;
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 8) {
    return;
  }
  int col_block = warp;
  int row_block_end = row_block_begin + kStateRowBlocksPerSplit;

  uint32_t a[4];
  int col_pair = (lane & 3) << 1;
  load_rowmajor_transposed_m16n16_a_addr(
      a,
      u_addr + uint32_t(u_tile16_block_offset(row_block_begin) *
                        sizeof(__nv_bfloat16)),
      kUTileStride,
      lane);

#pragma unroll
  for (int row_block = 0; row_block < kStateRowBlocksPerSplit; ++row_block) {
    int logical_row_block = row_block_begin + row_block;
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t next_a[4];
    if (logical_row_block + 1 < row_block_end) {
      load_rowmajor_transposed_m16n16_a_addr(
          next_a,
          u_addr + uint32_t(u_tile16_block_offset(logical_row_block + 1) *
                            sizeof(__nv_bfloat16)),
          kUTileStride,
          lane);
    }
    uint32_t state_frag[4];
    int state_block_off = state_tile16_split_block_offset(row_block, col_block);
    __nv_bfloat16* state_block = state + state_block_off;
    load_rowmajor_m16n16_a_addr(
        state_frag,
        state_addr + uint32_t(state_block_off * sizeof(__nv_bfloat16)),
        kStateTileStride,
        lane);
    mma_m16n8k16_bf16(c0, a, b[0], b[1]);
    mma_m16n8k16_bf16(c1, a, b[2], b[3]);

    __nv_bfloat162 updated = __hadd2(
        __hmul2(bf162_from_u32(state_frag[0]), gt_lo),
        __floats2bfloat162_rn(c0[0], c0[1]));
    __nv_bfloat162 updated_bottom = __hadd2(
        __hmul2(bf162_from_u32(state_frag[1]), gt_lo),
        __floats2bfloat162_rn(c0[2], c0[3]));
    __nv_bfloat162 updated_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[2]), gt_hi),
        __floats2bfloat162_rn(c1[0], c1[1]));
    __nv_bfloat162 updated_bottom_hi = __hadd2(
        __hmul2(bf162_from_u32(state_frag[3]), gt_hi),
        __floats2bfloat162_rn(c1[2], c1[3]));

    int local_row = lane >> 2;
    int state_idx_top = local_row * kStateTileStride + col_pair;
    int state_idx_bottom = (local_row + 8) * kStateTileStride + col_pair;
    bf162_store(state_block + state_idx_top, updated);
    bf162_store(state_block + state_idx_bottom, updated_bottom);
    bf162_store(state_block + state_idx_top + 8, updated_hi);
    bf162_store(state_block + state_idx_bottom + 8, updated_bottom_hi);
    if (logical_row_block + 1 < row_block_end) {
      a[0] = next_a[0];
      a[1] = next_a[1];
      a[2] = next_a[2];
      a[3] = next_a[3];
    }
  }
}

__device__ __forceinline__ void preload_update_state_inputs_128x128_dualcol(
    uint32_t (&b)[2][4],
    __nv_bfloat162 (&gt_lo)[2],
    __nv_bfloat162 (&gt_hi)[2],
    uint32_t kr_addr,
    __nv_bfloat16 const* __restrict__ gt,
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 4) {
    return;
  }
  int base_col_block = warp << 1;
  int col_pair = (lane & 3) << 1;
#pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    int col_block = base_col_block + bi;
    int col0 = col_block * kChunk;
    uint32_t kr_block_addr =
        kr_addr + uint32_t(tile16_col_block_offset(col_block) * sizeof(__nv_bfloat16));
    load_rowmajor_m16n16_b_addr(b[bi], kr_block_addr, kChunk, lane);
    int col = col0 + col_pair;
    gt_lo[bi] = bf162_load(gt + col);
    gt_hi[bi] = bf162_load(gt + col + 8);
  }
}

template <bool CompactState = false, bool BatchUpdates = false>
__device__ __forceinline__ void mma_update_state_128x128_dualcol_preloaded(
    __nv_bfloat16* __restrict__ state,
    uint32_t state_addr,
    uint32_t u_addr,
    uint32_t const (&b)[2][4],
    __nv_bfloat162 const (&gt_lo)[2],
    __nv_bfloat162 const (&gt_hi)[2],
    int tid) {
  int warp = tid >> 5;
  int lane = tid & 31;
  if (warp >= 4) {
    return;
  }
  int base_col_block = warp << 1;
  int col_pair = (lane & 3) << 1;

  uint32_t a[4];
  load_rowmajor_transposed_m16n16_a_addr(a, u_addr, kUTileStride, lane);

  if constexpr (!BatchUpdates) {
#pragma unroll
    for (int row0 = 0; row0 < kD; row0 += 16) {
      int row_block = row0 >> 4;
      uint32_t next_a[4];
      if (row0 + 16 < kD) {
        load_rowmajor_transposed_m16n16_a_addr(
            next_a,
            u_addr + uint32_t(u_tile16_block_offset(row_block + 1) * sizeof(__nv_bfloat16)),
            kUTileStride,
            lane);
      }
#pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        int col_block = base_col_block + bi;
        float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t state_frag[4];
        int state_block_off = selected_state_tile16_block_offset<CompactState>(row_block, col_block);
        __nv_bfloat16* state_block = state + state_block_off;
        load_selected_state_m16n16_a_addr<CompactState>(
            state_frag,
            state_addr + uint32_t(state_block_off * sizeof(__nv_bfloat16)),
            lane);
        mma_m16n8k16_bf16(c0, a, b[bi][0], b[bi][1]);
        mma_m16n8k16_bf16(c1, a, b[bi][2], b[bi][3]);

        __nv_bfloat162 updated = __hadd2(
            __hmul2(bf162_from_u32(state_frag[0]), gt_lo[bi]),
            __floats2bfloat162_rn(c0[0], c0[1]));
        __nv_bfloat162 updated_bottom = __hadd2(
            __hmul2(bf162_from_u32(state_frag[1]), gt_lo[bi]),
            __floats2bfloat162_rn(c0[2], c0[3]));
        __nv_bfloat162 updated_hi = __hadd2(
            __hmul2(bf162_from_u32(state_frag[2]), gt_hi[bi]),
            __floats2bfloat162_rn(c1[0], c1[1]));
        __nv_bfloat162 updated_bottom_hi = __hadd2(
            __hmul2(bf162_from_u32(state_frag[3]), gt_hi[bi]),
            __floats2bfloat162_rn(c1[2], c1[3]));

        int local_row = lane >> 2;
        int state_idx_top = selected_state_tile16_inner_offset<CompactState>(local_row, col_pair);
        int state_idx_bottom = selected_state_tile16_inner_offset<CompactState>(local_row + 8, col_pair);
        int state_idx_top_hi = selected_state_tile16_inner_offset<CompactState>(local_row, col_pair + 8);
        int state_idx_bottom_hi = selected_state_tile16_inner_offset<CompactState>(local_row + 8, col_pair + 8);
        bf162_store(state_block + state_idx_top, updated);
        bf162_store(state_block + state_idx_bottom, updated_bottom);
        bf162_store(state_block + state_idx_top_hi, updated_hi);
        bf162_store(state_block + state_idx_bottom_hi, updated_bottom_hi);
      }
      if (row0 + 16 < kD) {
        a[0] = next_a[0];
        a[1] = next_a[1];
        a[2] = next_a[2];
        a[3] = next_a[3];
      }
    }
    return;
  }

#pragma unroll
  for (int row0 = 0; row0 < kD; row0 += 16) {
    int row_block = row0 >> 4;
    uint32_t next_a[4];
    if (row0 + 16 < kD) {
      load_rowmajor_transposed_m16n16_a_addr(
          next_a,
          u_addr + uint32_t(u_tile16_block_offset(row_block + 1) * sizeof(__nv_bfloat16)),
          kUTileStride,
          lane);
    }
    float c0[2][4] = {};
    float c1[2][4] = {};
    uint32_t state_frag[2][4];
    __nv_bfloat16* state_block[2];
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      int col_block = base_col_block + bi;
      int state_block_off = selected_state_tile16_block_offset<CompactState>(row_block, col_block);
      state_block[bi] = state + state_block_off;
      load_selected_state_m16n16_a_addr<CompactState>(
          state_frag[bi],
          state_addr + uint32_t(state_block_off * sizeof(__nv_bfloat16)),
          lane);
      mma_m16n8k16_bf16(c0[bi], a, b[bi][0], b[bi][1]);
      mma_m16n8k16_bf16(c1[bi], a, b[bi][2], b[bi][3]);
    }

    int local_row = lane >> 2;
    int state_idx_top = selected_state_tile16_inner_offset<CompactState>(local_row, col_pair);
    int state_idx_bottom = selected_state_tile16_inner_offset<CompactState>(local_row + 8, col_pair);
    int state_idx_top_hi = selected_state_tile16_inner_offset<CompactState>(local_row, col_pair + 8);
    int state_idx_bottom_hi = selected_state_tile16_inner_offset<CompactState>(local_row + 8, col_pair + 8);
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      __nv_bfloat162 updated = __hadd2(
          __hmul2(bf162_from_u32(state_frag[bi][0]), gt_lo[bi]),
          __floats2bfloat162_rn(c0[bi][0], c0[bi][1]));
      __nv_bfloat162 updated_bottom = __hadd2(
          __hmul2(bf162_from_u32(state_frag[bi][1]), gt_lo[bi]),
          __floats2bfloat162_rn(c0[bi][2], c0[bi][3]));
      __nv_bfloat162 updated_hi = __hadd2(
          __hmul2(bf162_from_u32(state_frag[bi][2]), gt_hi[bi]),
          __floats2bfloat162_rn(c1[bi][0], c1[bi][1]));
      __nv_bfloat162 updated_bottom_hi = __hadd2(
          __hmul2(bf162_from_u32(state_frag[bi][3]), gt_hi[bi]),
          __floats2bfloat162_rn(c1[bi][2], c1[bi][3]));
      bf162_store(state_block[bi] + state_idx_top, updated);
      bf162_store(state_block[bi] + state_idx_bottom, updated_bottom);
      bf162_store(state_block[bi] + state_idx_top_hi, updated_hi);
      bf162_store(state_block[bi] + state_idx_bottom_hi, updated_bottom_hi);
    }
    if (row0 + 16 < kD) {
      a[0] = next_a[0];
      a[1] = next_a[1];
      a[2] = next_a[2];
      a[3] = next_a[3];
    }
  }
}

template <bool CompactState = false, bool BatchUpdates = false>
__device__ __forceinline__ void mma_update_state_128x128_dualcol(
    __nv_bfloat16* __restrict__ state,
    uint32_t state_addr,
    uint32_t kr_addr,
    uint32_t u_addr,
    __nv_bfloat16 const* __restrict__ gt,
    int tid) {
  uint32_t b[2][4];
  __nv_bfloat162 gt_lo[2];
  __nv_bfloat162 gt_hi[2];
  preload_update_state_inputs_128x128_dualcol(b, gt_lo, gt_hi, kr_addr, gt, tid);
  mma_update_state_128x128_dualcol_preloaded<CompactState, BatchUpdates>(
      state, state_addr, u_addr, b, gt_lo, gt_hi, tid);
}

template <bool FullTile, bool UseTmaInputs = false, class TmaMaps = TmaInputMaps>
__device__ __forceinline__ void load_recurrence_tile_async(
    __nv_bfloat16* __restrict__ kd,
    __nv_bfloat16* __restrict__ qd,
    __nv_bfloat16* __restrict__ kr,
    __nv_bfloat16* __restrict__ v_tile,
    __nv_bfloat16* __restrict__ inv,
    __nv_bfloat16* __restrict__ mqk,
    __nv_bfloat16* __restrict__ gt,
    __nv_bfloat16* __restrict__ beta_act,
    __nv_bfloat16 const* __restrict__ v,
    WorkspacePtrs ws,
    int ws_idx,
    int t0,
    int actual_len,
    int h_count,
    int head,
    TmaMaps tma_maps,
    uint64_t* __restrict__ tma_early_barrier,
    uint64_t* __restrict__ tma_kr_barrier,
    int tid) {
  constexpr int kVecElemsPerRow = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kVecElemsTile = kChunk * kVecElemsPerRow;
  if constexpr (UseTmaInputs) {
    if (tid == 0) {
      if constexpr (tma_early_stage_bytes<FullTile>() != 0) {
        mbarrier_arrive_expect_tx(
            tma_early_barrier, tma_early_stage_bytes<FullTile>());
      }
      if constexpr (use_tma_v<FullTile>()) {
        tma_load_3d(v_tile, tma_maps.v, tma_early_barrier, 0, t0, head);
      }
      if constexpr (use_combined_kdqkr_tma<FullTile>() &&
                    !use_combined_kdqkr_tma_triple<FullTile>()) {
        tma_load_4d(kd, tma_maps.kdqkr, tma_early_barrier, 0, 0, 0, ws_idx);
      } else {
        if constexpr (use_tma_kd_separate<FullTile>()) {
          if constexpr (kUseTmaTile3D) {
            tma_load_3d(kd, tma_maps.kd, tma_early_barrier, 0, 0, ws_idx);
          } else {
            tma_load_2d(kd, tma_maps.kd, tma_early_barrier, 0, ws_idx * kChunk);
          }
        }
        if constexpr (use_tma_qd_separate<FullTile>()) {
          if constexpr (kUseTmaTile3D) {
            tma_load_3d(qd, tma_maps.qd, tma_early_barrier, 0, 0, ws_idx);
          } else {
            tma_load_2d(qd, tma_maps.qd, tma_early_barrier, 0, ws_idx * kChunk);
          }
        }
        if constexpr (use_tma_kr_separate<FullTile>() &&
                      !use_kr_tma_lookahead<FullTile>() &&
                      !use_kr_tma_grouped<FullTile>()) {
          mbarrier_arrive_expect_tx(
              tma_kr_barrier, tma_kr_stage_bytes<FullTile>());
          if constexpr (kUseTmaKr1D) {
            tma_load_1d(kr, tma_maps.kr, tma_kr_barrier, ws_idx * kTileElems);
          } else if constexpr (kUseTmaKrWide2D) {
            tma_load_2d(
                kr, tma_maps.kr, tma_kr_barrier, 0, ws_idx * kKrTmaWideRows);
          } else if constexpr (kUseTmaTile3D) {
            tma_load_3d(kr, tma_maps.kr, tma_kr_barrier, 0, 0, ws_idx);
          } else {
            tma_load_2d(kr, tma_maps.kr, tma_kr_barrier, 0, ws_idx * kChunk);
          }
          if constexpr (kUseTmaGtLate) {
            tma_load_2d(gt, tma_maps.gt, tma_kr_barrier, 0, ws_idx);
          }
        }
      }
    }
  }
  if constexpr (!UseTmaInputs ||
                !use_tma_kd<FullTile>() ||
                !use_tma_qd<FullTile>() ||
                !use_tma_kr<FullTile>()) {
    uint32_t kd_smem = smem_addr_u32(kd);
    uint32_t qd_smem = smem_addr_u32(qd);
    uint32_t kr_smem = smem_addr_u32(kr);
    uint64_t kd_gmem = reinterpret_cast<uint64_t>(
        ws.kd + int64_t(ws_idx) * kTileElems);
    uint64_t qd_gmem = reinterpret_cast<uint64_t>(
        ws.qd + int64_t(ws_idx) * kTileElems);
    uint64_t kr_gmem = reinterpret_cast<uint64_t>(
        ws.kr + int64_t(ws_idx) * kTileElems);
	    if constexpr (FullTile) {
	      uint32_t byte = tid * sizeof(uint4);
	      if constexpr (!UseTmaInputs || !use_tma_kd<FullTile>()) {
	        cp_async_16_addr(kd_smem + byte, kd_gmem + byte);
	      }
	      if constexpr (!UseTmaInputs || !use_tma_qd<FullTile>()) {
	        cp_async_16_addr(qd_smem + byte, qd_gmem + byte);
	      }
	      if constexpr (!UseTmaInputs || !use_tma_kr<FullTile>()) {
	        cp_async_16_addr(kr_smem + byte, kr_gmem + byte);
	      }
	    } else {
      for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
        uint32_t byte = vec * sizeof(uint4);
        if constexpr (!UseTmaInputs || !use_tma_kd<FullTile>()) {
          cp_async_16_addr(kd_smem + byte, kd_gmem + byte);
        }
        if constexpr (!UseTmaInputs || !use_tma_qd<FullTile>()) {
          cp_async_16_addr(qd_smem + byte, qd_gmem + byte);
        }
        if constexpr (!UseTmaInputs || !use_tma_kr<FullTile>()) {
          cp_async_16_addr(kr_smem + byte, kr_gmem + byte);
        }
      }
    }
  }

	  if constexpr (FullTile) {
		    if constexpr (!UseTmaInputs || !use_tma_v<FullTile>()) {
	      int row = tid / kVecElemsPerRow;
	      int col_vec = tid - row * kVecElemsPerRow;
	      int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
	      auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
	      auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
	      cp_async_16(dst_vec + col_vec, src_vec + col_vec);
	    }
	  } else {
    if (actual_len == kChunk) {
      for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
        int row = vec / kVecElemsPerRow;
        int col_vec = vec - row * kVecElemsPerRow;
        int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
        auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
        auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
        cp_async_16(dst_vec + col_vec, src_vec + col_vec);
      }
    } else {
      uint4 zero_vec{0u, 0u, 0u, 0u};
      for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
        int row = vec / kVecElemsPerRow;
        int col_vec = vec - row * kVecElemsPerRow;
        if (row < actual_len) {
          int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
          auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
          auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
          cp_async_16(dst_vec + col_vec, src_vec + col_vec);
        } else {
          auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
          dst_vec[col_vec] = zero_vec;
        }
      }
    }
  }
  constexpr int kLmVecElems = kLmElems * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  auto const* ws_inv_vec = reinterpret_cast<uint4 const*>(
      ws.inv + int64_t(ws_idx) * kLmElems);
  auto const* ws_mqk_vec = reinterpret_cast<uint4 const*>(
      ws.mqk + int64_t(ws_idx) * kLmElems);
  if (tid < kLmVecElems) {
    uint32_t byte = tid * sizeof(uint4);
    uint32_t inv_smem = smem_addr_u32(inv);
    uint32_t mqk_smem = smem_addr_u32(mqk);
    uint64_t inv_gmem = reinterpret_cast<uint64_t>(ws_inv_vec);
    uint64_t mqk_gmem = reinterpret_cast<uint64_t>(ws_mqk_vec);
    cp_async_16_addr(inv_smem + byte, inv_gmem + byte);
    cp_async_16_addr(mqk_smem + byte, mqk_gmem + byte);
  }
  constexpr int kGtVecElems = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if constexpr (!UseTmaInputs || !kUseTmaGtLate) {
  if (tid < kGtVecElems) {
    auto const* ws_gt_vec = reinterpret_cast<uint4 const*>(
        ws.gt + int64_t(ws_idx) * kD);
    uint32_t byte = tid * sizeof(uint4);
    uint32_t gt_smem = smem_addr_u32(gt);
    uint64_t gt_gmem = reinterpret_cast<uint64_t>(ws_gt_vec);
    cp_async_16_addr(gt_smem + byte, gt_gmem + byte);
  }
  }
  constexpr int kBetaVecElems = kChunk * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if (tid < kBetaVecElems) {
    auto const* ws_beta_act_vec = reinterpret_cast<uint4 const*>(
        ws.beta_act + int64_t(ws_idx) * kChunk);
    uint32_t byte = tid * sizeof(uint4);
    uint32_t beta_smem = smem_addr_u32(beta_act);
    uint64_t beta_gmem = reinterpret_cast<uint64_t>(ws_beta_act_vec);
    cp_async_16_addr(beta_smem + byte, beta_gmem + byte);
  }
}

template <bool FullTile, bool UseTmaInputs = false, class TmaMaps = TmaInputMaps>
__device__ __forceinline__ void load_kr_tma_tile_only_async(
    __nv_bfloat16* __restrict__ kr,
    __nv_bfloat16* __restrict__ gt,
    WorkspacePtrs ws,
    int ws_idx,
    TmaMaps tma_maps,
    uint64_t* __restrict__ tma_kr_barrier,
    int tid) {
  if constexpr (UseTmaInputs &&
                (use_kr_tma_lookahead<FullTile>() ||
                 use_kr_tma_grouped<FullTile>())) {
    if (tid == 0) {
      if constexpr (kUseTmaKr1D) {
        tma_load_1d(kr, tma_maps.kr, tma_kr_barrier, ws_idx * kTileElems);
      } else if constexpr (kUseTmaKrWide2D) {
        tma_load_2d(
            kr, tma_maps.kr, tma_kr_barrier, 0, ws_idx * kKrTmaWideRows);
      } else if constexpr (kUseTmaTile3D) {
        tma_load_3d(kr, tma_maps.kr, tma_kr_barrier, 0, 0, ws_idx);
      } else {
        tma_load_2d(kr, tma_maps.kr, tma_kr_barrier, 0, ws_idx * kChunk);
      }
      if constexpr (kUseTmaGtLate) {
        tma_load_2d(gt, tma_maps.gt, tma_kr_barrier, 0, ws_idx);
      }
    }
  }
}

template <bool FullTile, bool WindowV = false>
__device__ __forceinline__ void load_recurrence_tile_async_legacy(
    __nv_bfloat16* __restrict__ kd,
    __nv_bfloat16* __restrict__ qd,
    __nv_bfloat16* __restrict__ kr,
    __nv_bfloat16* __restrict__ v_tile,
    __nv_bfloat16* __restrict__ inv,
    __nv_bfloat16* __restrict__ mqk,
    __nv_bfloat16* __restrict__ gt,
    __nv_bfloat16* __restrict__ beta_act,
    __nv_bfloat16 const* __restrict__ v,
    WorkspacePtrs ws,
    int ws_idx,
    int t0,
    int actual_len,
    int h_count,
    int head,
    int tid,
    int v_col_vec_begin = 0,
    int v_col_vec_count = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4))) {
  constexpr int kVecElemsPerRow = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kVecElemsTile = kChunk * kVecElemsPerRow;
  {
    uint32_t kd_smem = smem_addr_u32(kd);
    uint32_t qd_smem = smem_addr_u32(qd);
    uint32_t kr_smem = smem_addr_u32(kr);
    uint64_t kd_gmem = reinterpret_cast<uint64_t>(
        ws.kd + int64_t(ws_idx) * kTileElems);
    uint64_t qd_gmem = reinterpret_cast<uint64_t>(
        ws.qd + int64_t(ws_idx) * kTileElems);
    uint64_t kr_gmem = reinterpret_cast<uint64_t>(
        ws.kr + int64_t(ws_idx) * kTileElems);
    if constexpr (FullTile) {
      uint32_t byte = tid * sizeof(uint4);
      cp_async_16_addr(kd_smem + byte, kd_gmem + byte);
      cp_async_16_addr(qd_smem + byte, qd_gmem + byte);
      cp_async_16_addr(kr_smem + byte, kr_gmem + byte);
    } else {
      for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
        uint32_t byte = vec * sizeof(uint4);
        cp_async_16_addr(kd_smem + byte, kd_gmem + byte);
        cp_async_16_addr(qd_smem + byte, qd_gmem + byte);
        cp_async_16_addr(kr_smem + byte, kr_gmem + byte);
      }
    }
  }

  if constexpr (FullTile) {
    int row = tid / kVecElemsPerRow;
    int col_vec = tid - row * kVecElemsPerRow;
    if constexpr (WindowV) {
      if (col_vec >= v_col_vec_begin &&
          col_vec < v_col_vec_begin + v_col_vec_count) {
        int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
        auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
        auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
        cp_async_16(dst_vec + col_vec, src_vec + col_vec);
      }
    } else {
      int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
      auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
      auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
      cp_async_16(dst_vec + col_vec, src_vec + col_vec);
    }
  } else {
    if (actual_len == kChunk) {
      for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
        int row = vec / kVecElemsPerRow;
        int col_vec = vec - row * kVecElemsPerRow;
        int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
        auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
        auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
        cp_async_16(dst_vec + col_vec, src_vec + col_vec);
      }
    } else {
      uint4 zero_vec{0u, 0u, 0u, 0u};
      for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
        int row = vec / kVecElemsPerRow;
        int col_vec = vec - row * kVecElemsPerRow;
        if (row < actual_len) {
          int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
          auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
          auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
          cp_async_16(dst_vec + col_vec, src_vec + col_vec);
        } else {
          auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
          dst_vec[col_vec] = zero_vec;
        }
      }
    }
  }

  constexpr int kLmVecElems = kLmElems * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  auto const* ws_inv_vec = reinterpret_cast<uint4 const*>(
      ws.inv + int64_t(ws_idx) * kLmElems);
  auto const* ws_mqk_vec = reinterpret_cast<uint4 const*>(
      ws.mqk + int64_t(ws_idx) * kLmElems);
  if (tid < kLmVecElems) {
    uint32_t byte = tid * sizeof(uint4);
    uint32_t inv_smem = smem_addr_u32(inv);
    uint32_t mqk_smem = smem_addr_u32(mqk);
    uint64_t inv_gmem = reinterpret_cast<uint64_t>(ws_inv_vec);
    uint64_t mqk_gmem = reinterpret_cast<uint64_t>(ws_mqk_vec);
    cp_async_16_addr(inv_smem + byte, inv_gmem + byte);
    cp_async_16_addr(mqk_smem + byte, mqk_gmem + byte);
  }

  constexpr int kGtVecElems = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if (tid < kGtVecElems) {
    auto const* ws_gt_vec = reinterpret_cast<uint4 const*>(
        ws.gt + int64_t(ws_idx) * kD);
    uint32_t byte = tid * sizeof(uint4);
    uint32_t gt_smem = smem_addr_u32(gt);
    uint64_t gt_gmem = reinterpret_cast<uint64_t>(ws_gt_vec);
    cp_async_16_addr(gt_smem + byte, gt_gmem + byte);
  }

  constexpr int kBetaVecElems = kChunk * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if (tid < kBetaVecElems) {
    auto const* ws_beta_act_vec = reinterpret_cast<uint4 const*>(
        ws.beta_act + int64_t(ws_idx) * kChunk);
    uint32_t byte = tid * sizeof(uint4);
    uint32_t beta_smem = smem_addr_u32(beta_act);
    uint64_t beta_gmem = reinterpret_cast<uint64_t>(ws_beta_act_vec);
    cp_async_16_addr(beta_smem + byte, beta_gmem + byte);
  }
}

__device__ __forceinline__ void load_recurrence_tile_async_legacy_cooperative(
    __nv_bfloat16* __restrict__ kd,
    __nv_bfloat16* __restrict__ qd,
    __nv_bfloat16* __restrict__ kr,
    __nv_bfloat16* __restrict__ v_tile,
    __nv_bfloat16* __restrict__ inv,
    __nv_bfloat16* __restrict__ mqk,
    __nv_bfloat16* __restrict__ gt,
    __nv_bfloat16* __restrict__ beta_act,
    __nv_bfloat16 const* __restrict__ v,
    WorkspacePtrs ws,
    int ws_idx,
    int t0,
    int h_count,
    int head,
    int tid) {
  constexpr int kVecElemsPerRow = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kVecElemsTile = kChunk * kVecElemsPerRow;
  uint32_t kd_smem = smem_addr_u32(kd);
  uint32_t qd_smem = smem_addr_u32(qd);
  uint32_t kr_smem = smem_addr_u32(kr);
  uint64_t kd_gmem = reinterpret_cast<uint64_t>(
      ws.kd + int64_t(ws_idx) * kTileElems);
  uint64_t qd_gmem = reinterpret_cast<uint64_t>(
      ws.qd + int64_t(ws_idx) * kTileElems);
  uint64_t kr_gmem = reinterpret_cast<uint64_t>(
      ws.kr + int64_t(ws_idx) * kTileElems);
  for (int vec = tid; vec < kVecElemsTile; vec += blockDim.x) {
    uint32_t byte = vec * sizeof(uint4);
    cp_async_16_addr(kd_smem + byte, kd_gmem + byte);
    cp_async_16_addr(qd_smem + byte, qd_gmem + byte);
    cp_async_16_addr(kr_smem + byte, kr_gmem + byte);
    int row = vec / kVecElemsPerRow;
    int col_vec = vec - row * kVecElemsPerRow;
    int64_t src = (int64_t(t0 + row) * h_count + head) * kD;
    auto const* src_vec = reinterpret_cast<uint4 const*>(v + src);
    auto* dst_vec = reinterpret_cast<uint4*>(v_tile + row * kVStageStride);
    cp_async_16(dst_vec + col_vec, src_vec + col_vec);
  }

  constexpr int kLmVecElems = kLmElems * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if (tid < kLmVecElems) {
    auto const* ws_inv_vec = reinterpret_cast<uint4 const*>(
        ws.inv + int64_t(ws_idx) * kLmElems);
    auto const* ws_mqk_vec = reinterpret_cast<uint4 const*>(
        ws.mqk + int64_t(ws_idx) * kLmElems);
    uint32_t byte = tid * sizeof(uint4);
    cp_async_16_addr(smem_addr_u32(inv) + byte, reinterpret_cast<uint64_t>(ws_inv_vec) + byte);
    cp_async_16_addr(smem_addr_u32(mqk) + byte, reinterpret_cast<uint64_t>(ws_mqk_vec) + byte);
  }
  constexpr int kGtVecElems = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if (tid < kGtVecElems) {
    auto const* ws_gt_vec = reinterpret_cast<uint4 const*>(
        ws.gt + int64_t(ws_idx) * kD);
    uint32_t byte = tid * sizeof(uint4);
    cp_async_16_addr(smem_addr_u32(gt) + byte, reinterpret_cast<uint64_t>(ws_gt_vec) + byte);
  }
  constexpr int kBetaVecElems = kChunk * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  if (tid < kBetaVecElems) {
    auto const* ws_beta_act_vec = reinterpret_cast<uint4 const*>(
        ws.beta_act + int64_t(ws_idx) * kChunk);
    uint32_t byte = tid * sizeof(uint4);
    cp_async_16_addr(
        smem_addr_u32(beta_act) + byte,
        reinterpret_cast<uint64_t>(ws_beta_act_vec) + byte);
  }
}

template <bool FullTile, bool UseTmaInputs = false, class TmaMaps = TmaInputMaps>
__device__ __forceinline__ void load_kr_tma_tile_async(
    __nv_bfloat16* __restrict__ kr,
    __nv_bfloat16* __restrict__ gt,
    WorkspacePtrs ws,
    int ws_idx,
    TmaMaps tma_maps,
    uint64_t* __restrict__ tma_kr_barrier,
    int tid) {
  if constexpr (UseTmaInputs && use_kr_tma_lookahead<FullTile>()) {
    if (tid == 0) {
      mbarrier_arrive_expect_tx(
          tma_kr_barrier, tma_kr_stage_bytes<FullTile>());
    }
    load_kr_tma_tile_only_async<FullTile, UseTmaInputs>(
        kr, gt, ws, ws_idx, tma_maps, tma_kr_barrier, tid);
  }
}

template <bool FullTile, bool UseTmaInputs = false, class TmaMaps = TmaInputMaps>
__device__ __forceinline__ void load_kdqkr_triple_async(
    __nv_bfloat16* __restrict__ kdqkr_stage,
    int ws_idx,
    TmaMaps tma_maps,
    uint64_t* __restrict__ tma_barrier,
    int tid) {
  if constexpr (UseTmaInputs && use_combined_kdqkr_tma_triple<FullTile>()) {
    if (tid == 0) {
      mbarrier_arrive_expect_tx(
          tma_barrier, 3u * kTileElems * sizeof(__nv_bfloat16));
      tma_load_4d(kdqkr_stage, tma_maps.kdqkr, tma_barrier, 0, 0, 0, ws_idx);
    }
  }
}

template <bool FullTile, bool UseTmaInputs = false, class TmaMaps = TmaInputMaps>
__device__ __forceinline__ void load_kr_pair_async(
    __nv_bfloat16* __restrict__ kr_stage_base,
    int ws_idx,
    bool has_next_tile,
    TmaMaps tma_maps,
    uint64_t* __restrict__ tma_barrier,
    int tid) {
  if constexpr (UseTmaInputs && use_tma_kr_pair<FullTile>()) {
    if (tid == 0) {
      uint32_t bytes = (has_next_tile ? 2u : 1u) *
          kTileElems * sizeof(__nv_bfloat16);
      mbarrier_arrive_expect_tx(tma_barrier, bytes);
      if (has_next_tile) {
        tma_load_2d(kr_stage_base, tma_maps.kr_pair, tma_barrier, 0, ws_idx * kChunk);
      } else {
        tma_load_2d(kr_stage_base, tma_maps.kr, tma_barrier, 0, ws_idx * kChunk);
      }
    }
  }
}

template <bool IsVarlen>
__device__ __forceinline__ void map_prepare_tile(
    int global_tile,
    int total_t,
    int n_seq,
    int64_t const* cu_seqlens,
    int& seq_idx,
    int& local_t,
    int64_t& bos,
    int64_t& eos) {
  int tiles_before = 0;
  seq_idx = -1;
  if constexpr (IsVarlen) {
    for (int i = 0; i < n_seq; ++i) {
      int slen = int(cu_seqlens[i + 1] - cu_seqlens[i]);
      int n_tiles = (slen + kChunk - 1) / kChunk;
      if (tiles_before + n_tiles > global_tile) {
        seq_idx = i;
        break;
      }
      tiles_before += n_tiles;
    }
    if (seq_idx < 0) {
      local_t = 0;
      bos = 0;
      eos = 0;
      return;
    }
    local_t = global_tile - tiles_before;
    bos = cu_seqlens[seq_idx];
    eos = cu_seqlens[seq_idx + 1];
  } else {
    if (n_seq == 1) {
      seq_idx = 0;
      local_t = global_tile;
      bos = 0;
      eos = total_t;
      return;
    }
    int t_seq = total_t / n_seq;
    int tiles_per_seq = (t_seq + kChunk - 1) / kChunk;
    seq_idx = global_tile / tiles_per_seq;
    local_t = global_tile - seq_idx * tiles_per_seq;
    bos = int64_t(seq_idx) * t_seq;
    eos = bos + t_seq;
  }
}

__global__ void ptx_flash_kda_prepare_tile_meta_kernel(
    int2* __restrict__ prepare_tile_meta,
    int2* __restrict__ prepare_full_tile_meta,
    int4* __restrict__ prepare_tail_tile_meta,
    int4* __restrict__ sequence_meta,
    int total_t,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles) {
  int global_tile = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (global_tile >= total_tiles) {
    return;
  }
  if (global_tile < n_seq) {
    int scheduled_seq = global_tile;
    int scheduled_len = int(cu_seqlens[scheduled_seq + 1] - cu_seqlens[scheduled_seq]);
    int rank = 0;
    for (int other = 0; other < n_seq; ++other) {
      int other_len = int(cu_seqlens[other + 1] - cu_seqlens[other]);
      if (other_len > scheduled_len || (other_len == scheduled_len && other < scheduled_seq)) {
        ++rank;
      }
    }
    int tile_base = 0;
    for (int seq_idx = 0; seq_idx < scheduled_seq; ++seq_idx) {
      int seq_len = int(cu_seqlens[seq_idx + 1] - cu_seqlens[seq_idx]);
      tile_base += (seq_len + kChunk - 1) / kChunk;
    }
    sequence_meta[rank] = make_int4(
        tile_base,
        int(cu_seqlens[scheduled_seq]),
        int(cu_seqlens[scheduled_seq + 1]),
        scheduled_seq);
    int full_tiles = scheduled_len / kChunk;
    int tail_len = scheduled_len - full_tiles * kChunk;
    prepare_tail_tile_meta[scheduled_seq] = tail_len > 0
        ? make_int4(
              tile_base + full_tiles,
              int(cu_seqlens[scheduled_seq]) + full_tiles * kChunk,
              tail_len,
              0)
        : make_int4(-1, 0, 0, 0);
  }
  if (global_tile < total_t / kChunk) {
    int full_tiles_before = 0;
    int workspace_tiles_before = 0;
    int2 full_meta = make_int2(-1, 0);
    for (int seq_idx = 0; seq_idx < n_seq; ++seq_idx) {
      int bos = int(cu_seqlens[seq_idx]);
      int seq_len = int(cu_seqlens[seq_idx + 1] - cu_seqlens[seq_idx]);
      int full_tiles = seq_len / kChunk;
      if (full_tiles_before + full_tiles > global_tile) {
        int local_tile = global_tile - full_tiles_before;
        full_meta = make_int2(
            workspace_tiles_before + local_tile,
            bos + local_tile * kChunk);
        break;
      }
      full_tiles_before += full_tiles;
      workspace_tiles_before += (seq_len + kChunk - 1) / kChunk;
    }
    prepare_full_tile_meta[global_tile] = full_meta;
  }
  int seq_idx = 0;
  int local_t = 0;
  int64_t bos = 0;
  int64_t eos = 0;
  map_prepare_tile<true>(
      global_tile, total_t, n_seq, cu_seqlens, seq_idx, local_t, bos, eos);
  int seq_len = int(eos - bos);
  int t0 = int(bos) + local_t * kChunk;
  int actual_len = min(kChunk, seq_len - local_t * kChunk);
  prepare_tile_meta[global_tile] = make_int2(t0, actual_len);
}

template <bool IsVarlen>
__device__ __forceinline__ void map_sequence(
    int seq_idx,
    int total_t,
    int n_seq,
    int64_t const* cu_seqlens,
    int4 const* sequence_meta,
    int& tile_base,
    int64_t& bos,
    int64_t& eos,
    int& state_seq) {
  if constexpr (IsVarlen) {
    int4 meta = sequence_meta[seq_idx];
    tile_base = meta.x;
    bos = meta.y;
    eos = meta.z;
    state_seq = meta.w;
  } else {
    state_seq = seq_idx;
    if (n_seq == 1) {
      bos = 0;
      eos = total_t;
      tile_base = 0;
      return;
    }
    int t_seq = total_t / n_seq;
    int tiles_per_seq = (t_seq + kChunk - 1) / kChunk;
    bos = int64_t(seq_idx) * t_seq;
    eos = bos + t_seq;
    tile_base = seq_idx * tiles_per_seq;
  }
}

__device__ __forceinline__ __half hzero() {
  return __float2half_rn(0.0f);
}

__device__ __forceinline__ __half hone() {
  return __float2half_rn(1.0f);
}

template <
    bool ScaleOne,
    bool IsVarlen,
    bool FullTiles = false,
    bool UseTmaKrStore = false,
    bool UseTmaInputLoad = false,
    bool CompactVarlenFullTiles = false,
    bool CompactVarlenTailTiles = false>
__global__ __launch_bounds__(kThreads, 2) void ptx_flash_kda_tma_prepare_kernel(
    __nv_bfloat16 const* __restrict__ q,
    __nv_bfloat16 const* __restrict__ k,
    __nv_bfloat16 const* __restrict__ g,
    __nv_bfloat16 const* __restrict__ beta,
    float const* __restrict__ a_log,
    float const* __restrict__ dt_bias,
    WorkspacePtrs ws,
    float scale,
    float gate_scale,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    CUtensorMap const* kd_store_map,
    CUtensorMap const* qd_store_map,
    CUtensorMap const* kr_store_map,
    CUtensorMap const* gt_store_map,
    CUtensorMap const* inv_store_map,
    CUtensorMap const* mqk_store_map,
    CUtensorMap const* q_load_map,
    CUtensorMap const* k_load_map,
    CUtensorMap const* g_load_map) {
  static_assert(!CompactVarlenFullTiles || (IsVarlen && FullTiles));
  static_assert(!CompactVarlenTailTiles || (IsVarlen && !FullTiles));
  static_assert(!CompactVarlenFullTiles || !CompactVarlenTailTiles);
  static_assert(!FullTiles || !IsVarlen || CompactVarlenFullTiles,
                "FullTiles varlen prepare requires compact metadata");
  extern __shared__ unsigned char smem_raw[];
  unsigned char* smem = smem_raw;
  constexpr bool kReuseInputStagesForTmaPrepare =
      UseTmaKrStore && kAssumeQkPreNormalized;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  if constexpr (!kReuseInputStagesForTmaPrepare) {
    q_norm = smem_alloc_aligned<__nv_bfloat16, 128>(smem, kPrepTileElems);
    k_norm = smem_alloc_aligned<__nv_bfloat16, 128>(smem, kPrepTileElems);
  }
  __nv_bfloat16* g_bf16 = smem_alloc_aligned<__nv_bfloat16, 128>(smem, kPrepTileElems);
  float* g_cumsum = smem_alloc<float>(smem, kPrepTileElems);
  __nv_bfloat16* g_total = smem_alloc<__nv_bfloat16>(smem, kD);
  __nv_bfloat16* k_decayed = smem_alloc<__nv_bfloat16>(smem, kPrepTileElems);
  __nv_bfloat16* q_decayed = smem_alloc<__nv_bfloat16>(smem, kPrepTileElems);
  __nv_bfloat16* k_inv = smem_alloc<__nv_bfloat16>(smem, kPrepTileElems);
  __nv_bfloat16* k_restored = smem_alloc<__nv_bfloat16>(smem, kPrepTileElems);
  __nv_bfloat16* mqk = smem_alloc<__nv_bfloat16>(smem, kLmElems);
  __half* beta_l = smem_alloc<__half>(smem, kChunk);
  __half* l_mat = nullptr;
  __half* inv_h = smem_alloc<__half>(smem, kLmElems);
  __half* lpow = nullptr;
  __half* prod = nullptr;
  if constexpr (!UseTmaKrStore || kUseTmaPrepareLmStore) {
    l_mat = smem_alloc<__half>(smem, kLmElems);
    lpow = smem_alloc<__half>(smem, kLmElems);
    prod = smem_alloc<__half>(smem, kLmElems);
  }
  float* l_tmp = smem_alloc<float>(smem, kLmElems);
  __nv_bfloat16* q_tma = nullptr;
  __nv_bfloat16* k_tma = nullptr;
  __nv_bfloat16* g_tma = nullptr;
  uint64_t* tma_input_barrier = nullptr;
  if constexpr (UseTmaInputLoad) {
    q_tma = smem_alloc_aligned<__nv_bfloat16, 128>(smem, kTileElems);
    k_tma = smem_alloc_aligned<__nv_bfloat16, 128>(smem, kTileElems);
    g_tma = smem_alloc_aligned<__nv_bfloat16, 128>(smem, kTileElems);
    tma_input_barrier = smem_alloc<uint64_t>(smem, 1);
  }

	  int prepare_tile = blockIdx.x;
	  int global_tile = prepare_tile;
	  int head = blockIdx.y;
	  int tid = threadIdx.x;
  __nv_bfloat16* q_input =
      kReuseInputStagesForTmaPrepare ? q_decayed : q_norm;
  __nv_bfloat16* k_input =
      kReuseInputStagesForTmaPrepare ? k_decayed : k_norm;
  if constexpr (UseTmaKrStore) {
    if (tid == 0 && kUseTmaPrepareDescriptorPrefetch) {
      if constexpr (kUseTmaPrepareKdQdStore) {
        prefetch_tma_descriptor(kd_store_map);
        prefetch_tma_descriptor(qd_store_map);
      }
      prefetch_tma_descriptor(kr_store_map);
      if constexpr (kUseTmaPrepareGtStore) {
        prefetch_tma_descriptor(gt_store_map);
      }
      if constexpr (kUseTmaPrepareLmStore) {
        prefetch_tma_descriptor(inv_store_map);
        prefetch_tma_descriptor(mqk_store_map);
      }
    }
  }
  if constexpr (UseTmaInputLoad) {
    if (tid == 0 && kUseTmaPrepareDescriptorPrefetch) {
      prefetch_tma_descriptor(q_load_map);
      prefetch_tma_descriptor(k_load_map);
      prefetch_tma_descriptor(g_load_map);
    }
  }

  int t0 = 0;
  int actual_len = kChunk;
  if constexpr (CompactVarlenFullTiles) {
    int2 meta = ws.prepare_full_tile_meta[prepare_tile];
    global_tile = meta.x;
    t0 = meta.y;
    if (global_tile < 0) {
      return;
    }
  } else if constexpr (CompactVarlenTailTiles) {
    int4 meta = ws.prepare_tail_tile_meta[prepare_tile];
    global_tile = meta.x;
    t0 = meta.y;
    actual_len = meta.z;
    if (global_tile < 0) {
      return;
    }
  } else if constexpr (IsVarlen) {
    int2 meta = ws.prepare_tile_meta[global_tile];
    t0 = meta.x;
    actual_len = meta.y;
    if (actual_len <= 0) {
      return;
    }
  } else {
    int seq_idx = 0;
    int local_t = 0;
    int64_t bos = 0;
    int64_t eos = 0;
    map_prepare_tile<false>(
        global_tile, total_t, n_seq, cu_seqlens, seq_idx, local_t, bos, eos);
    int seq_len = int(eos - bos);
    int t_tiles = (seq_len + kChunk - 1) / kChunk;
    if (local_t >= t_tiles) {
      return;
    }
    t0 = int(bos) + local_t * kChunk;
    if constexpr (!FullTiles) {
      actual_len = min(kChunk, seq_len - local_t * kChunk);
    }
  }

  constexpr int kVecElemsPerRow = kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kVecElemsTile = kChunk * kVecElemsPerRow;
  uint4 zero_vec{0u, 0u, 0u, 0u};
  bool loaded_inputs_with_tma = false;
  if constexpr (UseTmaInputLoad) {
    if (actual_len == kChunk) {
      if (tid == 0) {
        mbarrier_init(tma_input_barrier, 1);
      }
      __syncthreads();
      if (tid == 0) {
        mbarrier_arrive_expect_tx(
            tma_input_barrier,
            uint32_t(3 * kTileElems * sizeof(__nv_bfloat16)));
        tma_load_3d(q_tma, q_load_map, tma_input_barrier, 0, t0, head);
        tma_load_3d(k_tma, k_load_map, tma_input_barrier, 0, t0, head);
        tma_load_3d(g_tma, g_load_map, tma_input_barrier, 0, t0, head);
        mbarrier_wait(tma_input_barrier, 0);
        tma_store_fence();
      }
      __syncthreads();
#pragma unroll
      for (int vec = tid; vec < kVecElemsTile; vec += kThreads) {
        int row = vec / kVecElemsPerRow;
        int col_vec = vec - row * kVecElemsPerRow;
        int dst = row * kPrepStride + col_vec * 8;
        *reinterpret_cast<uint4*>(q_input + dst) =
            reinterpret_cast<uint4 const*>(q_tma)[vec];
        *reinterpret_cast<uint4*>(k_input + dst) =
            reinterpret_cast<uint4 const*>(k_tma)[vec];
        *reinterpret_cast<uint4*>(g_bf16 + dst) =
            reinterpret_cast<uint4 const*>(g_tma)[vec];
      }
      loaded_inputs_with_tma = true;
    }
  }
  if (!loaded_inputs_with_tma) {
    if constexpr (FullTiles) {
      int row = tid / kVecElemsPerRow;
      int col_vec = tid - row * kVecElemsPerRow;
      int dst = row * kPrepStride + col_vec * 8;
      int64_t base = (int64_t(t0 + row) * h_count + head) * kD;
      auto const* q_vec = reinterpret_cast<uint4 const*>(q + base);
      auto const* k_vec = reinterpret_cast<uint4 const*>(k + base);
      auto const* g_vec = reinterpret_cast<uint4 const*>(g + base);
      if constexpr (IsVarlen && !FullTiles) {
        *reinterpret_cast<uint4*>(q_input + dst) = q_vec[col_vec];
        *reinterpret_cast<uint4*>(k_input + dst) = k_vec[col_vec];
        *reinterpret_cast<uint4*>(g_bf16 + dst) = g_vec[col_vec];
      } else if constexpr (IsVarlen) {
        cp_async_16(q_input + dst, q_vec + col_vec);
        *reinterpret_cast<uint4*>(k_input + dst) = k_vec[col_vec];
        *reinterpret_cast<uint4*>(g_bf16 + dst) = g_vec[col_vec];
      } else {
        cp_async_16(q_input + dst, q_vec + col_vec);
        cp_async_16(k_input + dst, k_vec + col_vec);
        cp_async_16(g_bf16 + dst, g_vec + col_vec);
      }
    } else if (actual_len == kChunk) {
      int row = tid / kVecElemsPerRow;
      int col_vec = tid - row * kVecElemsPerRow;
      int dst = row * kPrepStride + col_vec * 8;
      int64_t base = (int64_t(t0 + row) * h_count + head) * kD;
      auto const* q_vec = reinterpret_cast<uint4 const*>(q + base);
      auto const* k_vec = reinterpret_cast<uint4 const*>(k + base);
      auto const* g_vec = reinterpret_cast<uint4 const*>(g + base);
      if constexpr (IsVarlen) {
        *reinterpret_cast<uint4*>(q_input + dst) = q_vec[col_vec];
        *reinterpret_cast<uint4*>(k_input + dst) = k_vec[col_vec];
        *reinterpret_cast<uint4*>(g_bf16 + dst) = g_vec[col_vec];
      } else {
        cp_async_16(q_input + dst, q_vec + col_vec);
        cp_async_16(k_input + dst, k_vec + col_vec);
        cp_async_16(g_bf16 + dst, g_vec + col_vec);
      }
    } else {
      int row = tid / kVecElemsPerRow;
      int col_vec = tid - row * kVecElemsPerRow;
      int dst = row * kPrepStride + col_vec * 8;
      if (row < actual_len) {
        int64_t base = (int64_t(t0 + row) * h_count + head) * kD;
        auto const* q_vec = reinterpret_cast<uint4 const*>(q + base);
        auto const* k_vec = reinterpret_cast<uint4 const*>(k + base);
        auto const* g_vec = reinterpret_cast<uint4 const*>(g + base);
        if constexpr (IsVarlen) {
          *reinterpret_cast<uint4*>(q_input + dst) = q_vec[col_vec];
          *reinterpret_cast<uint4*>(k_input + dst) = k_vec[col_vec];
          *reinterpret_cast<uint4*>(g_bf16 + dst) = g_vec[col_vec];
        } else {
          cp_async_16(q_input + dst, q_vec + col_vec);
          cp_async_16(k_input + dst, k_vec + col_vec);
          cp_async_16(g_bf16 + dst, g_vec + col_vec);
        }
      } else {
        *reinterpret_cast<uint4*>(q_input + dst) = zero_vec;
        *reinterpret_cast<uint4*>(k_input + dst) = zero_vec;
        *reinterpret_cast<uint4*>(g_bf16 + dst) = zero_vec;
      }
    }
    if constexpr (!IsVarlen || FullTiles) {
      cp_async_commit();
      cp_async_wait_all();
    }
  }
  __syncthreads();

  if constexpr (!kAssumeQkPreNormalized) {
  constexpr int elems_per_thread = 8;
  constexpr int threads_per_row = kD / elems_per_thread;
  int row = tid / threads_per_row;
  int col0 = (tid % threads_per_row) * elems_per_thread;
  float q_vals[elems_per_thread];
  float k_vals[elems_per_thread];
  float q_sq = 0.0f;
  float k_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < elems_per_thread; i += 2) {
    int src = row * kPrepStride + col0 + i;
    float2 qv = __bfloat1622float2(bf162_load(q_norm + src));
    float2 kv = __bfloat1622float2(bf162_load(k_norm + src));
    q_vals[i] = qv.x;
    q_vals[i + 1] = qv.y;
    k_vals[i] = kv.x;
    k_vals[i + 1] = kv.y;
    q_sq = fmaf(qv.x, qv.x, q_sq);
    q_sq = fmaf(qv.y, qv.y, q_sq);
    k_sq = fmaf(kv.x, kv.x, k_sq);
    k_sq = fmaf(kv.y, kv.y, k_sq);
  }
#pragma unroll
  for (int offset = 8; offset >= 1; offset >>= 1) {
    q_sq += __shfl_xor_sync(0xffffffffu, q_sq, offset);
    k_sq += __shfl_xor_sync(0xffffffffu, k_sq, offset);
  }
  float q_norm_err = q_sq > 1.0f ? q_sq - 1.0f : 1.0f - q_sq;
  float k_norm_err = k_sq > 1.0f ? k_sq - 1.0f : 1.0f - k_sq;
  bool q_unit_norm = kSkipUnitQkRenorm && q_norm_err <= 3.0e-3f;
  bool k_unit_norm = kSkipUnitQkRenorm && k_norm_err <= 3.0e-3f;
  float q_inv_norm = q_unit_norm ? 1.0f : ptx_rsqrt(q_sq + 1.0e-6f);
  float k_inv_norm = k_unit_norm ? 1.0f : ptx_rsqrt(k_sq + 1.0e-6f);
#pragma unroll
  for (int i = 0; i < elems_per_thread; i += 2) {
    int dst = row * kPrepStride + col0 + i;
    if (!q_unit_norm) {
      bf162_store(
          q_norm + dst,
          __floats2bfloat162_rn(
              q_vals[i] * q_inv_norm,
              q_vals[i + 1] * q_inv_norm));
    }
    if (!k_unit_norm) {
      bf162_store(
          k_norm + dst,
          __floats2bfloat162_rn(
              k_vals[i] * k_inv_norm,
              k_vals[i + 1] * k_inv_norm));
    }
  }
  __syncthreads();
  }

  int gate_col = tid & (kD - 1);
  int gate_segment = tid >> 7;
  float a_exp = ptx_ex2(a_log[head] * kLog2e);
  float dt = dt_bias[head * kD + gate_col];
  int gate_row_begin0 = gate_segment * (kChunk / 4);
  int gate_row_begin1 = gate_row_begin0 + kChunk / 2;
  float sum0 = 0.0f;
  float sum1 = 0.0f;
  if constexpr (FullTiles) {
#pragma unroll
    for (int local_row = 0; local_row < kChunk / 4; ++local_row) {
      int row0 = gate_row_begin0 + local_row;
      int row1 = gate_row_begin1 + local_row;
      float gv0 = bf16_to_f32(g_bf16[row0 * kPrepStride + gate_col]) + dt;
      float gv1 = bf16_to_f32(g_bf16[row1 * kPrepStride + gate_col]) + dt;
      gv0 = gate_scale * sigmoid_tanh_approx(a_exp * gv0);
      gv1 = gate_scale * sigmoid_tanh_approx(a_exp * gv1);
      sum0 += gv0;
      sum1 += gv1;
      g_cumsum[row0 * kPrepStride + gate_col] = sum0;
      g_cumsum[row1 * kPrepStride + gate_col] = sum1;
    }
  } else if (actual_len == kChunk) {
#pragma unroll
    for (int local_row = 0; local_row < kChunk / 4; ++local_row) {
      int row0 = gate_row_begin0 + local_row;
      int row1 = gate_row_begin1 + local_row;
      float gv0 = bf16_to_f32(g_bf16[row0 * kPrepStride + gate_col]) + dt;
      float gv1 = bf16_to_f32(g_bf16[row1 * kPrepStride + gate_col]) + dt;
      gv0 = gate_scale * sigmoid_tanh_approx(a_exp * gv0);
      gv1 = gate_scale * sigmoid_tanh_approx(a_exp * gv1);
      sum0 += gv0;
      sum1 += gv1;
      g_cumsum[row0 * kPrepStride + gate_col] = sum0;
      g_cumsum[row1 * kPrepStride + gate_col] = sum1;
    }
  } else {
#pragma unroll
    for (int local_row = 0; local_row < kChunk / 4; ++local_row) {
      int row0 = gate_row_begin0 + local_row;
      int row1 = gate_row_begin1 + local_row;
      float gv0 = 0.0f;
      float gv1 = 0.0f;
      if (row0 < actual_len) {
        gv0 = bf16_to_f32(g_bf16[row0 * kPrepStride + gate_col]) + dt;
        gv0 = gate_scale * sigmoid_tanh_approx(a_exp * gv0);
      }
      if (row1 < actual_len) {
        gv1 = bf16_to_f32(g_bf16[row1 * kPrepStride + gate_col]) + dt;
        gv1 = gate_scale * sigmoid_tanh_approx(a_exp * gv1);
      }
      sum0 += gv0;
      sum1 += gv1;
      g_cumsum[row0 * kPrepStride + gate_col] = sum0;
      g_cumsum[row1 * kPrepStride + gate_col] = sum1;
    }
  }
  __syncthreads();
  if (tid < kD) {
    float prefix_sum = g_cumsum[(kChunk / 4 - 1) * kPrepStride + gate_col];
#pragma unroll
    for (int segment = 1; segment < 4; ++segment) {
      int gate_row_begin = segment * (kChunk / 4);
      float segment_sum = g_cumsum[(gate_row_begin + kChunk / 4 - 1) * kPrepStride + gate_col];
#pragma unroll
      for (int row = gate_row_begin; row < gate_row_begin + kChunk / 4; ++row) {
        g_cumsum[row * kPrepStride + gate_col] += prefix_sum;
      }
      prefix_sum += segment_sum;
    }
    g_total[gate_col] = f32_to_bf16(ptx_ex2(prefix_sum));
  }
  __syncthreads();

  int transform_col = (tid << 1) & (kD - 1);
  __nv_bfloat162 transform_gt = bf162_load(g_total + transform_col);
  if constexpr (ScaleOne) {
#pragma unroll
    for (int pair = tid; pair < (kTileElems / 2); pair += kThreads) {
      int idx = pair << 1;
      int row = idx >> 7;
      int col = idx & (kD - 1);
      int off = row * kPrepStride + col;
      float gc0 = g_cumsum[off];
      float gc1 = g_cumsum[off + 1];
      float exp0 = ptx_ex2(gc0);
      float exp1 = ptx_ex2(gc1);
      __nv_bfloat162 exp_cum = __floats2bfloat162_rn(exp0, exp1);
      __nv_bfloat162 inv_cum = __floats2bfloat162_rn(ptx_rcp(exp0), ptx_rcp(exp1));
      __nv_bfloat162 qv;
      __nv_bfloat162 kv;
      qv = bf162_load(q_input + off);
      kv = bf162_load(k_input + off);
      __nv_bfloat162 kd = __hmul2(kv, exp_cum);
      __nv_bfloat162 ki = __hmul2(kv, inv_cum);
      int kr_dst = UseTmaKrStore ? tile16_col_offset(row, col) : off;
      bf162_store(q_decayed + off, __hmul2(qv, exp_cum));
      bf162_store(k_decayed + off, kd);
      bf162_store(k_inv + off, ki);
      bf162_store(k_restored + kr_dst, __hmul2(ki, transform_gt));
    }
	  } else {
    __nv_bfloat16 scale_bf16 = f32_to_bf16(scale);
    __nv_bfloat162 scale2 = make_bfloat162(scale_bf16, scale_bf16);
#pragma unroll
    for (int pair = tid; pair < (kTileElems / 2); pair += kThreads) {
      int idx = pair << 1;
      int row = idx >> 7;
      int col = idx & (kD - 1);
      int off = row * kPrepStride + col;
      float gc0 = g_cumsum[off];
      float gc1 = g_cumsum[off + 1];
      float exp0 = ptx_ex2(gc0);
      float exp1 = ptx_ex2(gc1);
      __nv_bfloat162 exp_cum = __floats2bfloat162_rn(exp0, exp1);
      __nv_bfloat162 inv_cum = __floats2bfloat162_rn(ptx_rcp(exp0), ptx_rcp(exp1));
      __nv_bfloat162 qv;
      __nv_bfloat162 kv;
      qv = bf162_load(q_input + off);
      kv = bf162_load(k_input + off);
      __nv_bfloat162 qd = __hmul2(__hmul2(qv, exp_cum), scale2);
      __nv_bfloat162 kd = __hmul2(kv, exp_cum);
      __nv_bfloat162 ki = __hmul2(kv, inv_cum);
      int kr_dst = UseTmaKrStore ? tile16_col_offset(row, col) : off;
      bf162_store(q_decayed + off, qd);
      bf162_store(k_decayed + off, kd);
      bf162_store(k_inv + off, ki);
      bf162_store(k_restored + kr_dst, __hmul2(ki, transform_gt));
    }
	  }
	  __syncthreads();

	  int ws_idx = head * total_tiles + global_tile;
  if constexpr (UseTmaKrStore) {
    if (tid == 0) {
      tma_store_fence();
      int kr_store_row =
          kUseTmaKrWide2D ? ws_idx * kKrTmaWideRows : ws_idx * kChunk;
      tma_store_2d(kr_store_map, k_restored, 0, kr_store_row);
      if constexpr (kUseTmaPrepareGtStore) {
        tma_store_2d(gt_store_map, g_total, 0, ws_idx);
      }
      tma_store_arrive();
    }
  }
  if constexpr (UseTmaKrStore && kUseTmaPrepareKdQdStore) {
    auto* kd_tma = q_norm;
    auto* qd_tma = k_norm;
    if constexpr (kReuseInputStagesForTmaPrepare) {
      auto* kdq_tma = reinterpret_cast<__nv_bfloat16*>(g_cumsum);
      kd_tma = kdq_tma;
      qd_tma = kdq_tma + kTileElems;
    }
    int early_inter_row = tid & 15;
    int early_inter_col = (tid >> 4) * 8;
    int early_inter_src = early_inter_row * kPrepStride + early_inter_col;
    uint4 kd_store_vec = *reinterpret_cast<uint4 const*>(k_decayed + early_inter_src);
    uint4 qd_store_vec = *reinterpret_cast<uint4 const*>(q_decayed + early_inter_src);
    reinterpret_cast<uint4*>(kd_tma)[tid] = kd_store_vec;
    reinterpret_cast<uint4*>(qd_tma)[tid] = qd_store_vec;
    __syncthreads();
    if (tid == 0) {
      tma_store_fence();
      int kdq_store_row =
          kUseTmaPrepareKdQdWideStore ? ws_idx * kKrTmaWideRows : ws_idx * kChunk;
      tma_store_2d(kd_store_map, kd_tma, 0, kdq_store_row);
      tma_store_2d(qd_store_map, qd_tma, 0, kdq_store_row);
      tma_store_arrive();
    }
  }
	  if (tid >= 64 && tid < 64 + kChunk) {
    int beta_row = tid - 64;
    float b = (FullTiles || actual_len == kChunk || beta_row < actual_len)
        ? bf16_to_f32(beta[int64_t(t0 + beta_row) * h_count + head])
        : 0.0f;
    float beta_sig = sigmoid_tanh_approx(b);
    beta_l[beta_row] = __float2half_rn(beta_sig);
    ws.beta_act[int64_t(ws_idx) * kChunk + beta_row] =
        f32_to_bf16((FullTiles || actual_len == kChunk || beta_row < actual_len) ? beta_sig : 0.0f);
  }

  mma_prepare_l_mqk_16x16(k_decayed, q_decayed, k_inv, l_tmp, mqk, tid);
  __syncthreads();

  if (tid < (kLmElems / 2)) {
    int idx = tid << 1;
    int i = idx / kChunk;
    int j0 = idx - i * kChunk;
    int j1 = j0 + 1;
    __half beta_i = beta_l[i];
    __half lh0 = __float2half_rn(l_tmp[idx]);
    __half lh1 = __float2half_rn(l_tmp[idx + 1]);
    lh0 = (i <= j0) ? hzero() : __hmul(lh0, beta_i);
    lh1 = (i <= j1) ? hzero() : __hmul(lh1, beta_i);
    __half inv0 = __hsub((i == j0) ? hone() : hzero(), lh0);
    __half inv1 = __hsub((i == j1) ? hone() : hzero(), lh1);
    if constexpr (!UseTmaKrStore) {
      *reinterpret_cast<__half2*>(l_mat + idx) = __halves2half2(lh0, lh1);
    }
    *reinterpret_cast<__half2*>(inv_h + idx) = __halves2half2(inv0, inv1);
  }
  if constexpr (!UseTmaKrStore) {
    __syncthreads();
  }

  constexpr int kPrepareInverseRounds = UseTmaKrStore ? 0 : 1;
  if constexpr (kPrepareInverseRounds > 0) {
    mma_half_matmul_16x16(l_mat, l_mat, lpow, tid);
    __syncthreads();
#pragma unroll
    for (int round = 0; round < kPrepareInverseRounds; ++round) {
      mma_half_matmul_16x16(inv_h, lpow, prod, tid);
      __syncthreads();
      if (tid < kLmElems) {
        inv_h[tid] = __hadd(inv_h[tid], prod[tid]);
      }
      __syncthreads();
      if (round != 0) {
        mma_half_matmul_16x16(lpow, lpow, prod, tid);
        __syncthreads();
        if (tid < kLmElems) {
          lpow[tid] = prod[tid];
        }
        __syncthreads();
      }
    }
  }

  auto* ws_kd_base = ws.kd + int64_t(ws_idx) * kTileElems;
  auto* ws_qd_base = ws.qd + int64_t(ws_idx) * kTileElems;
  auto* ws_kr_base = ws.kr + int64_t(ws_idx) * kTileElems;
  int inter_row = tid & 15;
  int inter_col = (tid >> 4) * 8;
  int inter_src = inter_row * kPrepStride + inter_col;
	  if constexpr (UseTmaKrStore) {
	    if constexpr (kUseTmaPrepareKdQdStore) {
	    } else {
	      reinterpret_cast<uint4*>(ws_kd_base)[tid] =
	          *reinterpret_cast<uint4 const*>(k_decayed + inter_src);
	      reinterpret_cast<uint4*>(ws_qd_base)[tid] =
	          *reinterpret_cast<uint4 const*>(q_decayed + inter_src);
	    }
	  } else {
    reinterpret_cast<uint4*>(ws_kd_base)[tid] =
        *reinterpret_cast<uint4 const*>(k_decayed + inter_src);
    reinterpret_cast<uint4*>(ws_qd_base)[tid] =
        *reinterpret_cast<uint4 const*>(q_decayed + inter_src);
	    int col_block = tid >> 5;
	    int rem = tid & 31;
	    int tile_row = rem >> 1;
	    int tile_col = (col_block << 4) + ((rem & 1) << 3);
	    int tile_src = tile_row * kPrepStride + tile_col;
	    reinterpret_cast<uint4*>(ws_kr_base)[tid] =
	        *reinterpret_cast<uint4 const*>(k_restored + tile_src);
  }
  if ((!UseTmaKrStore || !kUseTmaPrepareGtStore) && tid < (kD / 2)) {
    int col = tid << 1;
    bf162_store(
        ws.gt + int64_t(ws_idx) * kD + col,
        bf162_load(g_total + col));
  }
  if constexpr (UseTmaKrStore && kUseTmaPrepareLmStore) {
    if (tid < (kLmElems / 2)) {
      int idx = tid << 1;
      int row = idx / kChunk;
      int col = idx - row * kChunk;
      int inter = inter16_offset(row, col);
      auto* inv_tma = reinterpret_cast<__nv_bfloat16*>(l_mat);
      auto* mqk_tma = reinterpret_cast<__nv_bfloat16*>(prod);
      __half2 inv2 = *reinterpret_cast<__half2 const*>(inv_h + idx);
      float2 inv_f = __half22float2(inv2);
      bf162_store(inv_tma + inter, __floats2bfloat162_rn(inv_f.x, inv_f.y));
      bf162_store(mqk_tma + inter, bf162_load(mqk + idx));
    }
    __syncthreads();
    if (tid == 0) {
      tma_store_fence();
      tma_store_2d(inv_store_map, reinterpret_cast<__nv_bfloat16*>(l_mat), 0, ws_idx);
      tma_store_2d(mqk_store_map, reinterpret_cast<__nv_bfloat16*>(prod), 0, ws_idx);
      tma_store_arrive();
    }
  } else if (tid < (kLmElems / 2)) {
    int idx = tid << 1;
    int row = idx / kChunk;
    int col = idx - row * kChunk;
    int64_t off = int64_t(ws_idx) * kLmElems + inter16_offset(row, col);
    __half2 inv2 = *reinterpret_cast<__half2 const*>(inv_h + idx);
    float2 inv_f = __half22float2(inv2);
    bf162_store(ws.inv + off, __floats2bfloat162_rn(inv_f.x, inv_f.y));
    bf162_store(ws.mqk + off, bf162_load(mqk + idx));
  }
  if constexpr (UseTmaKrStore && kUseTmaPrepareStoreWait) {
    if (tid == 0) {
      tma_store_wait0();
    }
  }
	}

template <
    bool IsVarlen,
    bool FullTiles,
    bool UseTmaInputs = false,
    bool HasStateIn = false,
    bool HasStateOut = false,
    bool StateFP32 = false,
    class TmaMaps = TmaInputMaps,
    bool CompactState = false,
    bool BatchDualColUpdate = false>
__device__ __forceinline__ void ptx_flash_kda_tma_recurrence_impl(
    unsigned char* smem_raw,
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    TmaMaps tma_maps) {
  static_assert(!FullTiles || !IsVarlen, "FullTiles is only valid for fixed-length recurrence");
  static_assert(
      !UseTmaInputs || use_tma_kr_only<FullTiles>() || (FullTiles && !IsVarlen),
      "general TMA input loads are only valid for fixed full tiles");
  unsigned char* smem = smem_raw;
  __nv_bfloat16* state = smem_alloc<__nv_bfloat16>(
      smem, CompactState ? kCompactStateElems : kStateElems);
  __nv_bfloat16* kd_stage = nullptr;
  __nv_bfloat16* qd_stage = nullptr;
  __nv_bfloat16* kr_stage = nullptr;
  constexpr int kKdQdKrStages =
      (UseTmaInputs && use_combined_kdqkr_tma_triple<FullTiles>()) ? 3 : 2;
  if constexpr (UseTmaInputs && use_combined_kdqkr_tma<FullTiles>()) {
    __nv_bfloat16* kdqkr_stage =
        smem_alloc_recurrence_stage<UseTmaInputs, true, __nv_bfloat16>(
            smem, kKdQdKrStages * 3 * kTileElems);
    kd_stage = kdqkr_stage;
    qd_stage = kdqkr_stage + kTileElems;
    kr_stage = kdqkr_stage + 2 * kTileElems;
  } else {
    kd_stage =
        smem_alloc_recurrence_stage<UseTmaInputs, use_tma_kd<FullTiles>(), __nv_bfloat16>(
            smem, 2 * kTileElems);
    qd_stage =
        smem_alloc_recurrence_stage<UseTmaInputs, use_tma_qd<FullTiles>(), __nv_bfloat16>(
            smem, 2 * kTileElems);
    constexpr int kKrStages =
        (UseTmaInputs && (use_kr_tma_lookahead<FullTiles>() ||
                          use_kr_tma_grouped<FullTiles>()))
        ? kr_tma_stage_count<FullTiles>()
        : 2;
    kr_stage =
        smem_alloc_recurrence_stage<UseTmaInputs, use_tma_kr<FullTiles>(), __nv_bfloat16>(
            smem, kKrStages * kTileElems);
  }
  __nv_bfloat16* v_stage =
      smem_alloc_recurrence_stage<UseTmaInputs, false, __nv_bfloat16>(smem, 2 * kVStageElems);
  __nv_bfloat16* inv_stage =
      smem_alloc_recurrence_stage<UseTmaInputs, false, __nv_bfloat16>(smem, 2 * kLmStageElems);
  __nv_bfloat16* mqk_stage =
      smem_alloc_recurrence_stage<UseTmaInputs, false, __nv_bfloat16>(smem, 2 * kLmStageElems);
  __nv_bfloat16* beta_act_stage =
      smem_alloc_recurrence_stage<UseTmaInputs, false, __nv_bfloat16>(smem, 2 * kBetaStageStride);
  constexpr int kGtStages =
      (UseTmaInputs && kUseTmaGtLate &&
       (use_kr_tma_lookahead<FullTiles>() ||
        use_kr_tma_grouped<FullTiles>()))
      ? kr_tma_stage_count<FullTiles>()
      : 2;
  __nv_bfloat16* gt_stage =
      smem_alloc_recurrence_stage<UseTmaInputs, kUseTmaGtLate, __nv_bfloat16>(
          smem, kGtStages * kD);
  __nv_bfloat16* u_tile = smem_alloc<__nv_bfloat16>(smem, kUTileElems);
  __nv_bfloat16* out_stage = nullptr;
  if constexpr (UseTmaInputs && kUseTmaOut) {
    out_stage =
        smem_alloc_recurrence_stage<UseTmaInputs, true, __nv_bfloat16>(smem, 2 * kTileElems);
  }
  uint64_t* tma_barriers = nullptr;
  if constexpr (UseTmaInputs) {
    tma_barriers = smem_alloc<uint64_t>(smem, tma_barrier_count<FullTiles>());
  }
  uint32_t state_smem_addr = smem_addr_u32(state);
  uint32_t kd_stage_smem_addr = smem_addr_u32(kd_stage);
  uint32_t qd_stage_smem_addr = smem_addr_u32(qd_stage);
  uint32_t kr_stage_smem_addr = smem_addr_u32(kr_stage);
  uint32_t v_stage_smem_addr = smem_addr_u32(v_stage);
  uint32_t inv_stage_smem_addr = smem_addr_u32(inv_stage);
  uint32_t mqk_stage_smem_addr = smem_addr_u32(mqk_stage);
  uint32_t u_tile_smem_addr = smem_addr_u32(u_tile);
  constexpr int kKdQdKrStageStride =
      (UseTmaInputs && use_combined_kdqkr_tma<FullTiles>())
      ? 3 * kTileElems
      : kTileElems;

  int seq = IsVarlen && UseTmaInputs ? blockIdx.y : blockIdx.x;
  int head = IsVarlen && UseTmaInputs ? blockIdx.x : blockIdx.y;
  int tid = threadIdx.x;
  if (seq >= n_seq || head >= h_count) {
    return;
  }

  if constexpr (UseTmaInputs) {
    if (tid < tma_barrier_count<FullTiles>()) {
      mbarrier_init(tma_barriers + tid, 1);
    }
    if (tid == 0 && kPrefetchTmaDescriptors) {
      if constexpr (use_tma_kd_separate<FullTiles>()) {
        prefetch_tma_descriptor(tma_maps.kd);
      }
      if constexpr (use_tma_qd_separate<FullTiles>()) {
        prefetch_tma_descriptor(tma_maps.qd);
      }
      if constexpr (use_tma_kr_separate<FullTiles>()) {
        prefetch_tma_descriptor(tma_maps.kr);
      }
      if constexpr (kUseTmaOut) {
        if (tma_maps.out != nullptr) {
          prefetch_tma_descriptor(tma_maps.out);
        }
      }
    }
    __syncthreads();
  }

  int tile_base = 0;
  int64_t bos = 0;
  int64_t eos = 0;
  int state_seq = 0;
  map_sequence<IsVarlen>(
      seq, total_t, n_seq, cu_seqlens, ws.sequence_meta, tile_base, bos, eos, state_seq);
  int seq_len = int(eos - bos);
  int t_tiles = (seq_len + kChunk - 1) / kChunk;
  int64_t state_base = (int64_t(state_seq) * h_count + head) * kD * kD;
  constexpr int kStateVecElemsPerRow =
      kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kStateVecElems = kD * kStateVecElemsPerRow;
  int ws_base_idx = head * total_tiles + tile_base;

  if constexpr (HasStateIn && StateFP32) {
    for (int pair = tid; pair < (kD * kD / 2); pair += blockDim.x) {
      int row = pair >> 6;
      int col = (pair & ((kD / 2) - 1)) << 1;
      float2 value =
          *reinterpret_cast<float2 const*>(initial_state_fp32 + state_base + int64_t(row) * kD + col);
      bf162_store(state + selected_state_tile16_offset<CompactState>(row, col), f322_to_bf162(value));
    }
  } else if constexpr (HasStateIn) {
    auto const* initial_vec = reinterpret_cast<uint4 const*>(initial_state_bf16 + state_base);
#pragma unroll
    for (int vec = tid; vec < kStateVecElems; vec += blockDim.x) {
      int row = vec / kStateVecElemsPerRow;
      int col = (vec - row * kStateVecElemsPerRow) * 8;
      cp_async_16(state + selected_state_tile16_offset<CompactState>(row, col), initial_vec + vec);
    }
    cp_async_commit();
    cp_async_wait_all();
  } else {
    uint4 zero_vec{0u, 0u, 0u, 0u};
#pragma unroll
    for (int vec = tid; vec < kStateVecElems; vec += blockDim.x) {
      int row = vec / kStateVecElemsPerRow;
      int col = (vec - row * kStateVecElemsPerRow) * 8;
      auto* dst = reinterpret_cast<uint4*>(state + selected_state_tile16_offset<CompactState>(row, col));
      *dst = zero_vec;
    }
  }
  __syncthreads();

  if (t_tiles > 0) {
    int t0 = int(bos);
    int actual_len = kChunk;
    if constexpr (!FullTiles) {
      actual_len = min(kChunk, seq_len);
	    }
	    int ws_idx = ws_base_idx;
	    load_kdqkr_triple_async<FullTiles, UseTmaInputs>(
	        kd_stage,
	        ws_idx,
	        tma_maps,
	        tma_barriers,
	        tid);
	    if (t_tiles > 1) {
	      load_kdqkr_triple_async<FullTiles, UseTmaInputs>(
	          kd_stage + kKdQdKrStageStride,
	          ws_idx + 1,
	          tma_maps,
	          tma_barriers + 1,
	          tid);
	    }
	    load_kr_pair_async<FullTiles, UseTmaInputs>(
	        kr_stage,
	        ws_idx,
	        t_tiles > 1,
	        tma_maps,
	        tma_barriers,
	        tid);
      if constexpr (UseTmaInputs && use_kr_tma_grouped<FullTiles>()) {
        int group_tiles = min(kKrTmaGroupSize, t_tiles);
        if (tid == 0) {
          mbarrier_arrive_expect_tx(
              tma_barriers,
              uint32_t(group_tiles) * tma_kr_stage_bytes<FullTiles>());
        }
#pragma unroll
        for (int prefetch = 0; prefetch < kKrTmaGroupSize; ++prefetch) {
          if (prefetch < t_tiles) {
            load_kr_tma_tile_only_async<FullTiles, UseTmaInputs>(
                kr_stage + prefetch * kTileElems,
                gt_stage + prefetch * kD,
                ws,
                ws_idx + prefetch,
                tma_maps,
                tma_barriers,
                tid);
          }
        }
      } else if constexpr (UseTmaInputs && use_kr_tma_lookahead<FullTiles>()) {
        constexpr int kKrPrefetchDistance = kr_tma_stage_count<FullTiles>() - 1;
#pragma unroll
        for (int prefetch = 0; prefetch < kKrPrefetchDistance; ++prefetch) {
          if (prefetch < t_tiles) {
            int kr_stage_init = prefetch % kr_tma_stage_count<FullTiles>();
            load_kr_tma_tile_async<FullTiles, UseTmaInputs>(
                kr_stage + kr_stage_init * kTileElems,
                gt_stage + kr_stage_init * kD,
                ws,
                ws_idx + prefetch,
                tma_maps,
                tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_init),
                tid);
          }
        }
      }
	    load_recurrence_tile_async<FullTiles, UseTmaInputs>(
	        kd_stage, qd_stage, kr_stage, v_stage,
	        inv_stage, mqk_stage, gt_stage, beta_act_stage,
        v, ws, ws_idx, t0, actual_len, h_count, head,
        tma_maps, tma_barriers, tma_barriers + kr_tma_barrier_slot<FullTiles>(0), tid);
    cp_async_commit();
    cp_async_wait_all();
	    if constexpr (UseTmaInputs &&
	                  tma_early_stage_bytes<FullTiles>() != 0 &&
	                  !use_combined_kdqkr_tma_triple<FullTiles>()) {
      if (tid == 0) {
        mbarrier_wait(tma_barriers, 0);
      }
    }
    __syncthreads();
  }

  for (int tile = 0; tile < t_tiles; ++tile) {
    int t0 = int(bos) + tile * kChunk;
    int actual_len = kChunk;
    if constexpr (!FullTiles) {
      actual_len = min(kChunk, seq_len - tile * kChunk);
    }
	    int stage = tile & 1;
	    int kdqkr_stage = stage;
	    if constexpr (UseTmaInputs && use_combined_kdqkr_tma_triple<FullTiles>()) {
	      kdqkr_stage = tile % 3;
	    }
    int kr_stage_idx = kdqkr_stage;
    if constexpr (UseTmaInputs && use_kr_tma_grouped<FullTiles>()) {
      kr_stage_idx = ((tile / kKrTmaGroupSize) & 1) * kKrTmaGroupSize +
          (tile % kKrTmaGroupSize);
    } else if constexpr (UseTmaInputs && use_kr_tma_lookahead<FullTiles>()) {
      kr_stage_idx = tile % kr_tma_stage_count<FullTiles>();
    }
    __nv_bfloat16* beta_act = beta_act_stage + stage * kBetaStageStride;
    int gt_stage_idx = stage;
    if constexpr (UseTmaInputs && kUseTmaGtLate &&
                  (use_kr_tma_lookahead<FullTiles>() ||
                   use_kr_tma_grouped<FullTiles>())) {
      gt_stage_idx = kr_stage_idx;
    }
    __nv_bfloat16* gt = gt_stage + gt_stage_idx * kD;
    __nv_bfloat16* out_tile =
        (UseTmaInputs && kUseTmaOut) ? out_stage + stage * kTileElems : nullptr;
    bool store_out_to_smem = false;
    if constexpr (UseTmaInputs && kUseTmaOut) {
      store_out_to_smem = tma_maps.out != nullptr && actual_len == kChunk;
    }
	    uint32_t kdqkr_stage_bytes =
	        uint32_t(kdqkr_stage * kKdQdKrStageStride * sizeof(__nv_bfloat16));
    uint32_t kr_stage_bytes = uint32_t(
        kr_stage_idx *
        ((UseTmaInputs && use_combined_kdqkr_tma<FullTiles>())
             ? kKdQdKrStageStride
             : kTileElems) *
        sizeof(__nv_bfloat16));
	    uint32_t lm_stage_bytes = uint32_t(stage * kLmStageElems * sizeof(__nv_bfloat16));

    if (tile + 1 < t_tiles) {
	      int next_tile = tile + 1;
	      int next_stage = next_tile & 1;
	      int next_kdqkr_stage = next_stage;
	      if constexpr (UseTmaInputs && use_combined_kdqkr_tma_triple<FullTiles>()) {
	        next_kdqkr_stage = next_tile % 3;
	      }
      int next_t0 = int(bos) + next_tile * kChunk;
      int next_actual_len = kChunk;
      if constexpr (!FullTiles) {
        next_actual_len = min(kChunk, seq_len - next_tile * kChunk);
      }
      int next_ws_idx = ws_base_idx + next_tile;
      int next_kr_stage = next_kdqkr_stage;
      if constexpr (UseTmaInputs && use_kr_tma_lookahead<FullTiles>()) {
        next_kr_stage = next_tile % kr_tma_stage_count<FullTiles>();
      }
      load_recurrence_tile_async<FullTiles, UseTmaInputs>(
	          kd_stage + next_kdqkr_stage * kKdQdKrStageStride,
	          qd_stage + next_kdqkr_stage * kKdQdKrStageStride,
	          kr_stage + next_kr_stage * kTileElems,
          v_stage + next_stage * kVStageElems,
          inv_stage + next_stage * kLmStageElems,
          mqk_stage + next_stage * kLmStageElems,
          gt_stage + next_stage * kD,
          beta_act_stage + next_stage * kBetaStageStride,
          v, ws, next_ws_idx, next_t0, next_actual_len, h_count, head,
          tma_maps,
          tma_barriers + 2 * next_stage,
          tma_barriers + kr_tma_barrier_slot<FullTiles>(next_stage),
	          tid);
      if constexpr (UseTmaInputs && use_kr_tma_grouped<FullTiles>()) {
        int kr_tile = tile + kKrTmaGroupSize;
        if (kr_tile < t_tiles) {
          int kr_group = kr_tile / kKrTmaGroupSize;
          int kr_group_pos = kr_tile % kKrTmaGroupSize;
          int kr_stage_next =
              (kr_group & 1) * kKrTmaGroupSize + kr_group_pos;
          uint64_t* kr_barrier = tma_barriers + (kr_group & 1);
          if (kr_group_pos == 0 && tid == 0) {
            int group_tiles = min(kKrTmaGroupSize, t_tiles - kr_tile);
            mbarrier_arrive_expect_tx(
                kr_barrier,
                uint32_t(group_tiles) * tma_kr_stage_bytes<FullTiles>());
          }
          load_kr_tma_tile_only_async<FullTiles, UseTmaInputs>(
              kr_stage + kr_stage_next * kTileElems,
              gt_stage + kr_stage_next * kD,
              ws,
              ws_base_idx + kr_tile,
              tma_maps,
              kr_barrier,
              tid);
        }
      } else if constexpr (UseTmaInputs && use_kr_tma_lookahead<FullTiles>()) {
        int kr_tile = tile + kr_tma_stage_count<FullTiles>() - 1;
        if (kr_tile < t_tiles) {
          int kr_stage_next = kr_tile % kr_tma_stage_count<FullTiles>();
          load_kr_tma_tile_async<FullTiles, UseTmaInputs>(
              kr_stage + kr_stage_next * kTileElems,
              gt_stage + kr_stage_next * kD,
              ws,
              ws_base_idx + kr_tile,
              tma_maps,
              tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_next),
              tid);
        }
      }
	      cp_async_commit();
	    }

	    if constexpr (UseTmaInputs && use_combined_kdqkr_tma_triple<FullTiles>()) {
	      int tma_tile = tile + 2;
	      if (tma_tile < t_tiles) {
	        int tma_stage = tma_tile % 3;
	        load_kdqkr_triple_async<FullTiles, UseTmaInputs>(
	            kd_stage + tma_stage * kKdQdKrStageStride,
	            ws_base_idx + tma_tile,
	            tma_maps,
	            tma_barriers + tma_stage,
	            tid);
	      }
	      int tma_phase = (tile / 3) & 1;
	      mbarrier_wait(tma_barriers + kdqkr_stage, tma_phase);
	      __syncthreads();
	    }

    if constexpr (kUseDualColRecurrence) {
      mma_recurrence_output_tile_16x128_dualcol<
          FullTiles,
          (UseTmaInputs && use_tma_v<FullTiles>()) ? kD : kVStageStride,
          CompactState>(
          kd_stage_smem_addr + kdqkr_stage_bytes,
          qd_stage_smem_addr + kdqkr_stage_bytes,
          state_smem_addr,
          v_stage_smem_addr + uint32_t(stage * kVStageElems * sizeof(__nv_bfloat16)),
          beta_act,
          inv_stage_smem_addr + lm_stage_bytes,
          mqk_stage_smem_addr + lm_stage_bytes,
          u_tile,
          u_tile_smem_addr,
          out,
          out_tile,
          store_out_to_smem,
          t0, h_count, head, actual_len, tid);
    } else {
      mma_recurrence_output_tile_16x128<
          FullTiles,
          (UseTmaInputs && use_tma_v<FullTiles>()) ? kD : kVStageStride>(
          kd_stage_smem_addr + kdqkr_stage_bytes,
          qd_stage_smem_addr + kdqkr_stage_bytes,
          state_smem_addr,
          v_stage_smem_addr + uint32_t(stage * kVStageElems * sizeof(__nv_bfloat16)),
          beta_act,
          inv_stage_smem_addr + lm_stage_bytes,
          mqk_stage_smem_addr + lm_stage_bytes,
          u_tile,
          u_tile_smem_addr,
          out,
          out_tile,
          store_out_to_smem,
          t0, h_count, head, actual_len, tid);
    }
    if constexpr (UseTmaInputs && kUseTmaOut) {
      if (store_out_to_smem) {
        __syncthreads();
        if (tid == 0) {
          tma_store_fence();
          tma_store_3d(tma_maps.out, out_tile, 0, t0, head);
          tma_store_arrive();
        }
      }
    }
    bool synced_before_update_inputs = false;
	    if constexpr (FullTiles) {
	      if constexpr (UseTmaInputs && use_tma_kr_pair<FullTiles>()) {
	        if ((tile & 1) == 0) {
	          int pair_phase = (tile >> 1) & 1;
	          mbarrier_wait(tma_barriers, pair_phase);
	        }
	      } else if constexpr (UseTmaInputs && use_tma_kr_separate<FullTiles>()) {
	        int current_phase = kr_tma_phase<FullTiles>(tile);
        if constexpr (use_kr_tma_grouped<FullTiles>()) {
          if ((tile % kKrTmaGroupSize) == 0) {
            if (tid == 0) {
              mbarrier_wait(
                  tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_idx),
                  current_phase);
            }
            __syncthreads();
            synced_before_update_inputs = true;
          }
        } else if constexpr (kUseWarpKrTmaWaitPreload) {
          if ((tid & 31) == 0) {
            mbarrier_wait(tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_idx), current_phase);
          }
          __syncwarp();
        } else if constexpr (kUseAllThreadKrTmaWait) {
          mbarrier_wait(tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_idx), current_phase);
        } else {
          if (tid == 0) {
            mbarrier_wait(tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_idx), current_phase);
          }
          __syncthreads();
        }
	      }
      if constexpr (kUseDualColRecurrence) {
        uint32_t update_b[2][4];
        __nv_bfloat162 update_gt_lo[2];
        __nv_bfloat162 update_gt_hi[2];
        preload_update_state_inputs_128x128_dualcol(
            update_b,
            update_gt_lo,
            update_gt_hi,
            kr_stage_smem_addr + kr_stage_bytes,
            gt,
            tid);
        if constexpr (!UseTmaInputs || !use_tma_kr_separate<FullTiles>() ||
                      kUseWarpKrTmaWaitPreload) {
          __syncthreads();
        } else if constexpr (UseTmaInputs && use_kr_tma_grouped<FullTiles>()) {
          if (!synced_before_update_inputs) {
            __syncthreads();
          }
        }
        mma_update_state_128x128_dualcol_preloaded<CompactState, BatchDualColUpdate>(
            state,
            state_smem_addr,
            u_tile_smem_addr,
            update_b,
            update_gt_lo,
            update_gt_hi,
            tid);
      } else {
        uint32_t update_b[4];
        __nv_bfloat162 update_gt_lo;
        __nv_bfloat162 update_gt_hi;
        preload_update_state_inputs_128x128(
            update_b,
            update_gt_lo,
            update_gt_hi,
            kr_stage_smem_addr + kr_stage_bytes,
            gt,
            tid);
        if constexpr (!UseTmaInputs || !use_tma_kr_separate<FullTiles>() ||
                      kUseWarpKrTmaWaitPreload) {
          __syncthreads();
        } else if constexpr (UseTmaInputs && use_kr_tma_grouped<FullTiles>()) {
          if (!synced_before_update_inputs) {
            __syncthreads();
          }
        }
        mma_update_state_128x128_preloaded(
            state,
            state_smem_addr,
            u_tile_smem_addr,
            update_b,
            update_gt_lo,
            update_gt_hi,
            tid);
      }
    } else {
      if constexpr (UseTmaInputs && use_tma_kr_separate<FullTiles>()) {
        int current_phase = kr_tma_phase<FullTiles>(tile);
        mbarrier_wait(tma_barriers + kr_tma_barrier_slot<FullTiles>(kr_stage_idx), current_phase);
      }
      __syncthreads();
      if constexpr (kUseDualColRecurrence) {
        mma_update_state_128x128_dualcol<CompactState, BatchDualColUpdate>(
            state,
            state_smem_addr,
            kr_stage_smem_addr + kr_stage_bytes,
            u_tile_smem_addr,
            gt,
            tid);
      } else {
        mma_update_state_128x128(
            state,
            state_smem_addr,
            kr_stage_smem_addr + kr_stage_bytes,
            u_tile_smem_addr,
            gt,
            tid);
      }
    }
    if constexpr (UseTmaInputs && kUseTmaOut) {
      if (store_out_to_smem) {
        if (tid == 0) {
          tma_store_wait0();
        }
        __syncthreads();
      }
    }
	    if (tile + 1 < t_tiles) {
	      int next_stage = (tile + 1) & 1;
	      int next_phase = ((tile + 1) >> 1) & 1;
	      if constexpr (UseTmaInputs && use_tma_kr_pair<FullTiles>()) {
	        if ((tile & 1) == 1) {
	          int next_pair_tile = tile + 1;
	          load_kr_pair_async<FullTiles, UseTmaInputs>(
	              kr_stage,
	              ws_base_idx + next_pair_tile,
	              next_pair_tile + 1 < t_tiles,
	              tma_maps,
	              tma_barriers,
	              tid);
	        }
	      }
	      cp_async_wait_all();
	      if constexpr (UseTmaInputs &&
	                    tma_early_stage_bytes<FullTiles>() != 0 &&
	                    !use_combined_kdqkr_tma_triple<FullTiles>()) {
        if (tid == 0) {
          mbarrier_wait(tma_barriers + 2 * next_stage, next_phase);
        }
      }
      __syncthreads();
    } else if constexpr (HasStateOut) {
      __syncthreads();
    }
  }

  if constexpr (HasStateOut) {
    if constexpr (StateFP32) {
      for (int pair = tid; pair < (kD * kD / 2); pair += blockDim.x) {
        int row = pair >> 6;
        int col = (pair & ((kD / 2) - 1)) << 1;
        float2 value = bf162_to_f322(
            bf162_load(state + selected_state_tile16_offset<CompactState>(row, col)));
        *reinterpret_cast<float2*>(final_state_fp32 + state_base + int64_t(row) * kD + col) =
            value;
      }
    } else {
      auto* final_vec = reinterpret_cast<uint4*>(final_state_bf16 + state_base);
#pragma unroll
      for (int vec = tid; vec < kStateVecElems; vec += blockDim.x) {
        int row = vec / kStateVecElemsPerRow;
        int col = (vec - row * kStateVecElemsPerRow) * 8;
        final_vec[vec] =
            *reinterpret_cast<uint4 const*>(state + selected_state_tile16_offset<CompactState>(row, col));
      }
    }
  }
}

template <
    bool IsVarlen,
    bool FullTiles,
    bool UseTmaInputs = false,
    bool HasStateIn = false,
    bool HasStateOut = false,
    bool StateFP32 = false,
    bool BatchDualColUpdate = false>
__global__ __launch_bounds__(kThreads, 2) void ptx_flash_kda_tma_recurrence_kernel(
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    TmaInputMaps tma_maps) {
  extern __shared__ unsigned char smem_raw[];
  ptx_flash_kda_tma_recurrence_impl<
      IsVarlen,
      FullTiles,
      UseTmaInputs,
      HasStateIn,
      HasStateOut,
      StateFP32,
      TmaInputMaps,
      false,
      BatchDualColUpdate>(
      smem_raw,
      v,
      initial_state_bf16,
      initial_state_fp32,
      final_state_bf16,
      final_state_fp32,
      out,
      ws,
      total_t,
      h_count,
      n_seq,
      cu_seqlens,
      total_tiles,
      tma_maps);
}

template <bool HasStateIn = false, bool HasStateOut = false, bool StateFP32 = false>
__global__ __launch_bounds__(kThreads, 2) void ptx_flash_kda_tma_recurrence_compact_kernel(
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    TmaInputMaps tma_maps) {
  extern __shared__ unsigned char smem_raw[];
  ptx_flash_kda_tma_recurrence_impl<
      true,
      false,
      true,
      HasStateIn,
      HasStateOut,
      StateFP32,
      TmaInputMaps,
      true>(
      smem_raw,
      v,
      initial_state_bf16,
      initial_state_fp32,
      final_state_bf16,
      final_state_fp32,
      out,
      ws,
      total_t,
      h_count,
      n_seq,
      cu_seqlens,
      total_tiles,
      tma_maps);
}

template <
    bool IsVarlen,
    bool FullTiles,
    bool HasStateIn = false,
    bool HasStateOut = false,
    bool StateFP32 = false>
__global__ __launch_bounds__(kThreads, 2) void ptx_flash_kda_tma_recurrence_kr_kernel(
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    CUtensorMap const* kr_map) {
  extern __shared__ unsigned char smem_raw[];
  ptx_flash_kda_tma_recurrence_impl<
      IsVarlen,
      FullTiles,
      true,
      HasStateIn,
      HasStateOut,
      StateFP32,
      KrTmaInputMap>(
      smem_raw,
      v,
      initial_state_bf16,
      initial_state_fp32,
      final_state_bf16,
      final_state_fp32,
      out,
      ws,
      total_t,
      h_count,
      n_seq,
      cu_seqlens,
      total_tiles,
      KrTmaInputMap{kr_map});
}

template <
    bool IsVarlen,
    bool FullTiles,
    bool HasStateIn = false,
    bool HasStateOut = false,
    bool StateFP32 = false>
__global__ __launch_bounds__(kThreads, 2) void ptx_flash_kda_tma_recurrence_notma_kernel(
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles) {
  extern __shared__ unsigned char smem_raw[];
  ptx_flash_kda_tma_recurrence_impl<
      IsVarlen,
      FullTiles,
      false,
      HasStateIn,
      HasStateOut,
      StateFP32>(
      smem_raw,
      v,
      initial_state_bf16,
      initial_state_fp32,
      final_state_bf16,
      final_state_fp32,
      out,
      ws,
      total_t,
      h_count,
      n_seq,
      cu_seqlens,
      total_tiles,
      TmaInputMaps{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr});
}

template <
    int MinBlocksPerSm,
    bool IsVarlen,
    bool FullTiles,
    bool UseStaticState = false,
    bool HasStateIn = false,
    bool HasStateOut = false,
    bool StateFP32 = false,
    bool CompactState = false,
    bool DualCol = false,
    bool BatchDualColUpdate = false,
    bool CooperativeLoad = false>
__global__ __launch_bounds__(kThreads, MinBlocksPerSm) void ptx_flash_kda_tma_recurrence_legacy_kernel(
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    bool has_state_in,
    bool has_state_out,
    bool state_fp32) {
  static_assert(!FullTiles || !IsVarlen, "FullTiles is only valid for fixed-length recurrence");
  extern __shared__ unsigned char smem_raw[];
  unsigned char* smem = smem_raw;
  __nv_bfloat16* state = smem_alloc<__nv_bfloat16>(
      smem, CompactState ? kCompactStateElems : kStateElems);
  __nv_bfloat16* kd_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kTileElems);
  __nv_bfloat16* qd_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kTileElems);
  __nv_bfloat16* kr_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kTileElems);
  __nv_bfloat16* v_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kVStageElems);
  __nv_bfloat16* inv_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kLmStageElems);
  __nv_bfloat16* mqk_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kLmStageElems);
  __nv_bfloat16* beta_act_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kChunk);
  __nv_bfloat16* gt_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kD);
  __nv_bfloat16* u_tile = smem_alloc<__nv_bfloat16>(smem, kUTileElems);
  uint32_t state_smem_addr = smem_addr_u32(state);
  uint32_t kd_stage_smem_addr = smem_addr_u32(kd_stage);
  uint32_t qd_stage_smem_addr = smem_addr_u32(qd_stage);
  uint32_t kr_stage_smem_addr = smem_addr_u32(kr_stage);
  uint32_t v_stage_smem_addr = smem_addr_u32(v_stage);
  uint32_t inv_stage_smem_addr = smem_addr_u32(inv_stage);
  uint32_t mqk_stage_smem_addr = smem_addr_u32(mqk_stage);
  uint32_t u_tile_smem_addr = smem_addr_u32(u_tile);

  int seq = blockIdx.x;
  int head = blockIdx.y;
  int tid = threadIdx.x;
  int thread_stride = CooperativeLoad ? int(blockDim.x) : kThreads;
  if (seq >= n_seq || head >= h_count) {
    return;
  }

  int tile_base = 0;
  int64_t bos = 0;
  int64_t eos = 0;
  int state_seq = 0;
  map_sequence<IsVarlen>(
      seq, total_t, n_seq, cu_seqlens, ws.sequence_meta, tile_base, bos, eos, state_seq);
  int seq_len = int(eos - bos);
  int t_tiles = (seq_len + kChunk - 1) / kChunk;
  int64_t state_base = (int64_t(state_seq) * h_count + head) * kD * kD;
  constexpr int kStateVecElemsPerRow =
      kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kStateVecElems = kD * kStateVecElemsPerRow;
  int ws_base_idx = head * total_tiles + tile_base;

  if constexpr (UseStaticState) {
    if constexpr (HasStateIn && StateFP32) {
      for (int pair = tid; pair < (kD * kD / 2); pair += thread_stride) {
        int row = pair >> 6;
        int col = (pair & ((kD / 2) - 1)) << 1;
        float2 value =
            *reinterpret_cast<float2 const*>(initial_state_fp32 + state_base + int64_t(row) * kD + col);
        bf162_store(state + selected_state_tile16_offset<CompactState>(row, col), f322_to_bf162(value));
      }
    } else if constexpr (HasStateIn) {
      auto const* initial_vec = reinterpret_cast<uint4 const*>(initial_state_bf16 + state_base);
#pragma unroll
      for (int vec = tid; vec < kStateVecElems; vec += thread_stride) {
        int row = vec / kStateVecElemsPerRow;
        int col = (vec - row * kStateVecElemsPerRow) * 8;
        cp_async_16(state + selected_state_tile16_offset<CompactState>(row, col), initial_vec + vec);
      }
      cp_async_commit();
      cp_async_wait_all();
    } else {
      uint4 zero_vec{0u, 0u, 0u, 0u};
#pragma unroll
      for (int vec = tid; vec < kStateVecElems; vec += thread_stride) {
        int row = vec / kStateVecElemsPerRow;
        int col = (vec - row * kStateVecElemsPerRow) * 8;
        auto* dst = reinterpret_cast<uint4*>(state + selected_state_tile16_offset<CompactState>(row, col));
        *dst = zero_vec;
      }
    }
  } else {
    if (has_state_in && state_fp32) {
      for (int pair = tid; pair < (kD * kD / 2); pair += thread_stride) {
        int row = pair >> 6;
        int col = (pair & ((kD / 2) - 1)) << 1;
        float2 value =
            *reinterpret_cast<float2 const*>(initial_state_fp32 + state_base + int64_t(row) * kD + col);
        bf162_store(state + selected_state_tile16_offset<CompactState>(row, col), f322_to_bf162(value));
      }
    } else if (has_state_in) {
      auto const* initial_vec = reinterpret_cast<uint4 const*>(initial_state_bf16 + state_base);
#pragma unroll
      for (int vec = tid; vec < kStateVecElems; vec += thread_stride) {
        int row = vec / kStateVecElemsPerRow;
        int col = (vec - row * kStateVecElemsPerRow) * 8;
        cp_async_16(state + selected_state_tile16_offset<CompactState>(row, col), initial_vec + vec);
      }
      cp_async_commit();
      cp_async_wait_all();
    } else {
      uint4 zero_vec{0u, 0u, 0u, 0u};
#pragma unroll
      for (int vec = tid; vec < kStateVecElems; vec += thread_stride) {
        int row = vec / kStateVecElemsPerRow;
        int col = (vec - row * kStateVecElemsPerRow) * 8;
        auto* dst = reinterpret_cast<uint4*>(state + selected_state_tile16_offset<CompactState>(row, col));
        *dst = zero_vec;
      }
    }
  }
  __syncthreads();

  if (t_tiles > 0) {
    int t0 = int(bos);
    int actual_len = kChunk;
    if constexpr (!FullTiles) {
      actual_len = min(kChunk, seq_len);
    }
    int ws_idx = ws_base_idx;
    if constexpr (CooperativeLoad) {
      load_recurrence_tile_async_legacy_cooperative(
          kd_stage, qd_stage, kr_stage, v_stage,
          inv_stage, mqk_stage, gt_stage, beta_act_stage,
          v, ws, ws_idx, t0, h_count, head, tid);
    } else {
      load_recurrence_tile_async_legacy<FullTiles>(
          kd_stage, qd_stage, kr_stage, v_stage,
          inv_stage, mqk_stage, gt_stage, beta_act_stage,
          v, ws, ws_idx, t0, actual_len, h_count, head, tid);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
  }

  for (int tile = 0; tile < t_tiles; ++tile) {
    int t0 = int(bos) + tile * kChunk;
    int actual_len = kChunk;
    if constexpr (!FullTiles) {
      actual_len = min(kChunk, seq_len - tile * kChunk);
    }
    int stage = tile & 1;
    __nv_bfloat16* beta_act = beta_act_stage + stage * kChunk;
    __nv_bfloat16* gt = gt_stage + stage * kD;
    uint32_t tile_stage_bytes = uint32_t(stage * kTileElems * sizeof(__nv_bfloat16));
    uint32_t lm_stage_bytes = uint32_t(stage * kLmStageElems * sizeof(__nv_bfloat16));

    if (tile + 1 < t_tiles) {
      int next_tile = tile + 1;
      int next_stage = next_tile & 1;
      int next_t0 = int(bos) + next_tile * kChunk;
      int next_actual_len = kChunk;
      if constexpr (!FullTiles) {
        next_actual_len = min(kChunk, seq_len - next_tile * kChunk);
      }
      int next_ws_idx = ws_base_idx + next_tile;
      if constexpr (CooperativeLoad) {
        load_recurrence_tile_async_legacy_cooperative(
            kd_stage + next_stage * kTileElems,
            qd_stage + next_stage * kTileElems,
            kr_stage + next_stage * kTileElems,
            v_stage + next_stage * kVStageElems,
            inv_stage + next_stage * kLmStageElems,
            mqk_stage + next_stage * kLmStageElems,
            gt_stage + next_stage * kD,
            beta_act_stage + next_stage * kChunk,
            v, ws, next_ws_idx, next_t0, h_count, head, tid);
      } else {
        load_recurrence_tile_async_legacy<FullTiles>(
            kd_stage + next_stage * kTileElems,
            qd_stage + next_stage * kTileElems,
            kr_stage + next_stage * kTileElems,
            v_stage + next_stage * kVStageElems,
            inv_stage + next_stage * kLmStageElems,
            mqk_stage + next_stage * kLmStageElems,
            gt_stage + next_stage * kD,
            beta_act_stage + next_stage * kChunk,
            v, ws, next_ws_idx, next_t0, next_actual_len, h_count, head, tid);
      }
      cp_async_commit();
    }

    if constexpr (DualCol) {
      mma_recurrence_output_tile_16x128_dualcol<FullTiles, kVStageStride, CompactState>(
          kd_stage_smem_addr + tile_stage_bytes,
          qd_stage_smem_addr + tile_stage_bytes,
          state_smem_addr,
          v_stage_smem_addr + uint32_t(stage * kVStageElems * sizeof(__nv_bfloat16)),
          beta_act,
          inv_stage_smem_addr + lm_stage_bytes,
          mqk_stage_smem_addr + lm_stage_bytes,
          u_tile,
          u_tile_smem_addr,
          out,
          nullptr,
          false,
          t0, h_count, head, actual_len, tid);
    } else {
      mma_recurrence_output_tile_16x128<FullTiles, kVStageStride, CompactState>(
        kd_stage_smem_addr + tile_stage_bytes,
        qd_stage_smem_addr + tile_stage_bytes,
        state_smem_addr,
        v_stage_smem_addr + uint32_t(stage * kVStageElems * sizeof(__nv_bfloat16)),
        beta_act,
        inv_stage_smem_addr + lm_stage_bytes,
        mqk_stage_smem_addr + lm_stage_bytes,
        u_tile,
        u_tile_smem_addr,
        out,
        nullptr,
        false,
        t0, h_count, head, actual_len, tid);
    }
    if constexpr (FullTiles) {
      if constexpr (kUseFixedLegacyRowwiseUpdate) {
        __syncthreads();
        mma_update_state_128x128_rowwise(
            state,
            state_smem_addr,
            kr_stage_smem_addr + tile_stage_bytes,
            u_tile_smem_addr,
            gt,
            tid);
      } else {
        if constexpr (DualCol) {
          uint32_t update_b[2][4];
          __nv_bfloat162 update_gt_lo[2];
          __nv_bfloat162 update_gt_hi[2];
          preload_update_state_inputs_128x128_dualcol(
              update_b,
              update_gt_lo,
              update_gt_hi,
              kr_stage_smem_addr + tile_stage_bytes,
              gt,
              tid);
          __syncthreads();
          mma_update_state_128x128_dualcol_preloaded<CompactState, BatchDualColUpdate>(
              state,
              state_smem_addr,
              u_tile_smem_addr,
              update_b,
              update_gt_lo,
              update_gt_hi,
              tid);
        } else {
          uint32_t update_b[4];
          __nv_bfloat162 update_gt_lo;
          __nv_bfloat162 update_gt_hi;
          preload_update_state_inputs_128x128(
              update_b,
              update_gt_lo,
              update_gt_hi,
              kr_stage_smem_addr + tile_stage_bytes,
              gt,
              tid);
          __syncthreads();
          mma_update_state_128x128_preloaded<CompactState>(
              state,
              state_smem_addr,
              u_tile_smem_addr,
              update_b,
              update_gt_lo,
              update_gt_hi,
              tid);
        }
      }
    } else {
      __syncthreads();
      mma_update_state_128x128(
          state,
          state_smem_addr,
          kr_stage_smem_addr + tile_stage_bytes,
          u_tile_smem_addr,
          gt,
          tid);
    }

    if (tile + 1 < t_tiles) {
      cp_async_wait_all();
      __syncthreads();
    } else if constexpr (UseStaticState) {
      if constexpr (HasStateOut) {
        __syncthreads();
      }
    } else {
      if (has_state_out) {
        __syncthreads();
      }
    }
  }

  if constexpr (UseStaticState) {
    if constexpr (HasStateOut) {
      if constexpr (StateFP32) {
        for (int pair = tid; pair < (kD * kD / 2); pair += thread_stride) {
          int row = pair >> 6;
          int col = (pair & ((kD / 2) - 1)) << 1;
          float2 value = bf162_to_f322(
              bf162_load(state + selected_state_tile16_offset<CompactState>(row, col)));
          *reinterpret_cast<float2*>(final_state_fp32 + state_base + int64_t(row) * kD + col) =
              value;
        }
      } else {
        auto* final_vec = reinterpret_cast<uint4*>(final_state_bf16 + state_base);
#pragma unroll
        for (int vec = tid; vec < kStateVecElems; vec += thread_stride) {
          int row = vec / kStateVecElemsPerRow;
          int col = (vec - row * kStateVecElemsPerRow) * 8;
          final_vec[vec] =
              *reinterpret_cast<uint4 const*>(state + selected_state_tile16_offset<CompactState>(row, col));
        }
      }
    }
  } else if (has_state_out) {
    if (state_fp32) {
      for (int pair = tid; pair < (kD * kD / 2); pair += thread_stride) {
        int row = pair >> 6;
        int col = (pair & ((kD / 2) - 1)) << 1;
        float2 value = bf162_to_f322(
            bf162_load(state + selected_state_tile16_offset<CompactState>(row, col)));
        *reinterpret_cast<float2*>(final_state_fp32 + state_base + int64_t(row) * kD + col) =
            value;
      }
    } else {
      auto* final_vec = reinterpret_cast<uint4*>(final_state_bf16 + state_base);
#pragma unroll
      for (int vec = tid; vec < kStateVecElems; vec += thread_stride) {
        int row = vec / kStateVecElemsPerRow;
        int col = (vec - row * kStateVecElemsPerRow) * 8;
        final_vec[vec] =
            *reinterpret_cast<uint4 const*>(state + selected_state_tile16_offset<CompactState>(row, col));
      }
    }
  }
}

template <int FixedSplits, bool IsVarlen = false>
__global__ __launch_bounds__(kThreads, 2) void ptx_flash_kda_tma_recurrence_fixed_split_kernel(
    __nv_bfloat16 const* __restrict__ v,
    __nv_bfloat16 const* __restrict__ initial_state_bf16,
    float const* __restrict__ initial_state_fp32,
    __nv_bfloat16* __restrict__ final_state_bf16,
    float* __restrict__ final_state_fp32,
    __nv_bfloat16* __restrict__ out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* __restrict__ cu_seqlens,
    int total_tiles,
    bool has_state_in,
    bool has_state_out,
    bool state_fp32) {
  static_assert(kStateRowBlocks % FixedSplits == 0, "fixed split must divide state rows");
  constexpr int kStateRowBlocksPerSplit = kStateRowBlocks / FixedSplits;
  constexpr int kSplitStateElems =
      kStateRowBlocksPerSplit * (kD / kChunk) * kStateTileElems;
  extern __shared__ unsigned char smem_raw[];
  unsigned char* smem = smem_raw;
  __nv_bfloat16* state = smem_alloc<__nv_bfloat16>(smem, kSplitStateElems);
  __nv_bfloat16* kd_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kTileElems);
  __nv_bfloat16* qd_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kTileElems);
  __nv_bfloat16* kr_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kTileElems);
  __nv_bfloat16* v_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kVStageElems);
  __nv_bfloat16* inv_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kLmStageElems);
  __nv_bfloat16* mqk_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kLmStageElems);
  __nv_bfloat16* beta_act_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kChunk);
  __nv_bfloat16* gt_stage = smem_alloc<__nv_bfloat16>(smem, 2 * kD);
  __nv_bfloat16* u_tile = smem_alloc<__nv_bfloat16>(smem, kUTileElems);
  uint32_t state_smem_addr = smem_addr_u32(state);
  uint32_t kd_stage_smem_addr = smem_addr_u32(kd_stage);
  uint32_t qd_stage_smem_addr = smem_addr_u32(qd_stage);
  uint32_t kr_stage_smem_addr = smem_addr_u32(kr_stage);
  uint32_t v_stage_smem_addr = smem_addr_u32(v_stage);
  uint32_t inv_stage_smem_addr = smem_addr_u32(inv_stage);
  uint32_t mqk_stage_smem_addr = smem_addr_u32(mqk_stage);
  uint32_t u_tile_smem_addr = smem_addr_u32(u_tile);

  int seq = blockIdx.x;
  int head = blockIdx.y;
  int split = blockIdx.z;
  int tid = threadIdx.x;
  if (seq >= n_seq || head >= h_count || split >= FixedSplits) {
    return;
  }

  int row_block_begin = split * kStateRowBlocksPerSplit;
  int row_begin = row_block_begin * kChunk;
  constexpr int kVVecElemsPerStateBlock =
      kChunk * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  constexpr int kSplitVVecElems = kStateRowBlocksPerSplit * kVVecElemsPerStateBlock;
  int v_col_vec_begin = row_block_begin * kVVecElemsPerStateBlock;
  int tile_base = 0;
  int64_t bos = 0;
  int64_t eos = 0;
  int state_seq = 0;
  map_sequence<IsVarlen>(
      seq, total_t, n_seq, cu_seqlens, ws.sequence_meta, tile_base, bos, eos, state_seq);
  int seq_len = int(eos - bos);
  int t_tiles = seq_len / kChunk;
  int64_t state_base = (int64_t(state_seq) * h_count + head) * kD * kD;
  constexpr int kSplitRows = kStateRowBlocksPerSplit * kChunk;
  constexpr int kStateVecElemsPerRow =
      kD * int(sizeof(__nv_bfloat16)) / int(sizeof(uint4));
  int ws_base_idx = head * total_tiles + tile_base;

  if (has_state_in && state_fp32) {
    for (int pair = tid; pair < (kSplitRows * kD / 2); pair += kThreads) {
      int local_row = pair >> 6;
      int row = row_begin + local_row;
      int col = (pair & ((kD / 2) - 1)) << 1;
      float2 value =
          *reinterpret_cast<float2 const*>(initial_state_fp32 + state_base + int64_t(row) * kD + col);
      bf162_store(state + state_tile16_split_offset(local_row, col), f322_to_bf162(value));
    }
  } else if (has_state_in) {
    auto const* initial_vec = reinterpret_cast<uint4 const*>(initial_state_bf16 + state_base);
#pragma unroll
    for (int vec = tid; vec < kSplitRows * kStateVecElemsPerRow; vec += kThreads) {
      int local_row = vec / kStateVecElemsPerRow;
      int row = row_begin + local_row;
      int col_vec = vec % kStateVecElemsPerRow;
      int col = col_vec * 8;
      cp_async_16(
          state + state_tile16_split_offset(local_row, col),
          initial_vec + row * kStateVecElemsPerRow + col_vec);
    }
    cp_async_commit();
    cp_async_wait_all();
  } else {
    uint4 zero_vec{0u, 0u, 0u, 0u};
#pragma unroll
    for (int vec = tid; vec < kSplitRows * kStateVecElemsPerRow; vec += kThreads) {
      int local_row = vec / kStateVecElemsPerRow;
      int col_vec = vec % kStateVecElemsPerRow;
      int col = col_vec * 8;
      auto* dst = reinterpret_cast<uint4*>(state + state_tile16_split_offset(local_row, col));
      *dst = zero_vec;
    }
  }
  __syncthreads();

  if (t_tiles > 0) {
    int t0 = int(bos);
    int ws_idx = ws_base_idx;
    load_recurrence_tile_async_legacy<true, true>(
        kd_stage, qd_stage, kr_stage, v_stage,
        inv_stage, mqk_stage, gt_stage, beta_act_stage,
        v, ws, ws_idx, t0, kChunk, h_count, head, tid,
        v_col_vec_begin, kSplitVVecElems);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
  }

  for (int tile = 0; tile < t_tiles; ++tile) {
    int t0 = int(bos) + tile * kChunk;
    int stage = tile & 1;
    __nv_bfloat16* beta_act = beta_act_stage + stage * kChunk;
    __nv_bfloat16* gt = gt_stage + stage * kD;
    uint32_t tile_stage_bytes = uint32_t(stage * kTileElems * sizeof(__nv_bfloat16));
    uint32_t lm_stage_bytes = uint32_t(stage * kLmStageElems * sizeof(__nv_bfloat16));

    if (tile + 1 < t_tiles) {
      int next_tile = tile + 1;
      int next_stage = next_tile & 1;
      int next_t0 = int(bos) + next_tile * kChunk;
      int next_ws_idx = ws_base_idx + next_tile;
      load_recurrence_tile_async_legacy<true, true>(
          kd_stage + next_stage * kTileElems,
          qd_stage + next_stage * kTileElems,
          kr_stage + next_stage * kTileElems,
          v_stage + next_stage * kVStageElems,
          inv_stage + next_stage * kLmStageElems,
          mqk_stage + next_stage * kLmStageElems,
          gt_stage + next_stage * kD,
          beta_act_stage + next_stage * kChunk,
          v, ws, next_ws_idx, next_t0, kChunk, h_count, head, tid,
          v_col_vec_begin, kSplitVVecElems);
      cp_async_commit();
    }

    mma_recurrence_output_tile_16x128_split<true, FixedSplits>(
        kd_stage_smem_addr + tile_stage_bytes,
        qd_stage_smem_addr + tile_stage_bytes,
        state_smem_addr,
        v_stage_smem_addr + uint32_t(stage * kVStageElems * sizeof(__nv_bfloat16)),
        beta_act,
        inv_stage_smem_addr + lm_stage_bytes,
        mqk_stage_smem_addr + lm_stage_bytes,
        u_tile,
        u_tile_smem_addr,
        out,
        t0,
        h_count,
        head,
        tid,
        row_block_begin);
    uint32_t update_b[4];
    __nv_bfloat162 update_gt_lo;
    __nv_bfloat162 update_gt_hi;
    preload_update_state_inputs_128x128(
        update_b,
        update_gt_lo,
        update_gt_hi,
        kr_stage_smem_addr + tile_stage_bytes,
        gt,
        tid);
    __syncthreads();
    mma_update_state_128x128_split_preloaded<FixedSplits>(
        state,
        state_smem_addr,
        u_tile_smem_addr,
        update_b,
        update_gt_lo,
        update_gt_hi,
        tid,
        row_block_begin);

    if (tile + 1 < t_tiles) {
      cp_async_wait_all();
      __syncthreads();
    } else if (has_state_out) {
      __syncthreads();
    }
  }

  if (has_state_out) {
    if (state_fp32) {
      for (int pair = tid; pair < (kSplitRows * kD / 2); pair += kThreads) {
        int local_row = pair >> 6;
        int row = row_begin + local_row;
        int col = (pair & ((kD / 2) - 1)) << 1;
        float2 value = bf162_to_f322(
            bf162_load(state + state_tile16_split_offset(local_row, col)));
        *reinterpret_cast<float2*>(final_state_fp32 + state_base + int64_t(row) * kD + col) =
            value;
      }
    } else {
      auto* final_vec = reinterpret_cast<uint4*>(final_state_bf16 + state_base);
#pragma unroll
      for (int vec = tid; vec < kSplitRows * kStateVecElemsPerRow; vec += kThreads) {
        int local_row = vec / kStateVecElemsPerRow;
        int row = row_begin + local_row;
        int col_vec = vec % kStateVecElemsPerRow;
        int col = col_vec * 8;
        final_vec[row * kStateVecElemsPerRow + col_vec] =
            *reinterpret_cast<uint4 const*>(
                state + state_tile16_split_offset(local_row, col));
      }
    }
  }
}

template <bool UseTmaInputLoad, bool UseTmaKrStore = false>
size_t prepare_smem_bytes() {
  size_t bytes = 0;
  auto add = [&bytes](size_t n) {
    bytes = (bytes + 15u) & ~size_t(15u);
    bytes += n;
  };
  auto add_aligned = [&bytes](size_t n, size_t align) {
    bytes = (bytes + align - 1u) & ~(align - 1u);
    bytes += n;
  };
  constexpr bool kReuseInputStagesForTmaPrepare =
      UseTmaKrStore && kAssumeQkPreNormalized;
  if constexpr (!kReuseInputStagesForTmaPrepare) {
    add_aligned(kPrepTileElems * sizeof(__nv_bfloat16), 128);  // q_norm
    add_aligned(kPrepTileElems * sizeof(__nv_bfloat16), 128);  // k_norm
  }
  add_aligned(kPrepTileElems * sizeof(__nv_bfloat16), 128);  // g_bf16
  add(kPrepTileElems * sizeof(float));          // g_cumsum
  add(kD * sizeof(__nv_bfloat16));          // g_total
  add(kPrepTileElems * sizeof(__nv_bfloat16));  // k_decayed
  add(kPrepTileElems * sizeof(__nv_bfloat16));  // q_decayed
  add(kPrepTileElems * sizeof(__nv_bfloat16));  // k_inv
  add(kPrepTileElems * sizeof(__nv_bfloat16));  // k_restored
  add(kLmElems * sizeof(__nv_bfloat16));    // mqk
  add(kChunk * sizeof(__half));             // beta_l
  add(kLmElems * sizeof(__half));           // inv_h
  if constexpr (!UseTmaKrStore || kUseTmaPrepareLmStore) {
    add(kLmElems * sizeof(__half));         // l_mat
    add(kLmElems * sizeof(__half));         // lpow
    add(kLmElems * sizeof(__half));         // prod
  }
  add(kLmElems * sizeof(float));            // l_tmp
  if constexpr (UseTmaInputLoad) {
    add_aligned(kTileElems * sizeof(__nv_bfloat16), 128);  // q_tma
    add_aligned(kTileElems * sizeof(__nv_bfloat16), 128);  // k_tma
    add_aligned(kTileElems * sizeof(__nv_bfloat16), 128);  // g_tma
    add(sizeof(uint64_t));                                // input TMA barrier
  }
  return (bytes + 15u) & ~size_t(15u);
}

template <bool UseTmaInputs>
size_t recurrence_smem_bytes() {
  size_t bytes = 0;
  auto add = [&bytes](size_t n) {
    bytes = (bytes + 15u) & ~size_t(15u);
    bytes += n;
  };
  auto add_aligned = [&bytes](size_t n, size_t align) {
    bytes = (bytes + align - 1u) & ~(align - 1u);
    bytes += n;
  };
  auto add_stage = [&](size_t n, bool align_for_tma) {
    if constexpr (UseTmaInputs) {
      if (align_for_tma) {
        add_aligned(n, 128);
      } else {
        add(n);
      }
    } else {
      add(n);
    }
  };
  auto add_out_stage = [&](size_t n) {
    if constexpr (UseTmaInputs) {
      add_aligned(n, 128);
    } else {
      add(n);
    }
  };
  add(kStateElems * sizeof(__nv_bfloat16));     // state
  if constexpr (UseTmaInputs && kUseCombinedKdQdKrTma) {
    constexpr int kCombinedStages = kUseCombinedKdQdKrTmaTriple ? 3 : 2;
    add_stage(kCombinedStages * 3 * kTileElems * sizeof(__nv_bfloat16), true);  // kd/qd/kr stages
  } else {
    add_stage(2 * kTileElems * sizeof(__nv_bfloat16), kUseTmaKd);  // kd_stage
    add_stage(2 * kTileElems * sizeof(__nv_bfloat16), kUseTmaQd);  // qd_stage
    constexpr int kKrStages =
        (UseTmaInputs && (use_kr_tma_lookahead<true>() ||
                          use_kr_tma_grouped<true>()))
        ? kr_tma_stage_count<true>()
        : 2;
    add_stage(kKrStages * kTileElems * sizeof(__nv_bfloat16), kUseTmaKr);  // kr_stage
  }
  add_stage(2 * kVStageElems * sizeof(__nv_bfloat16), false);  // v_stage
  add_stage(2 * kLmStageElems * sizeof(__nv_bfloat16), false);  // inv_stage
  add_stage(2 * kLmStageElems * sizeof(__nv_bfloat16), false);  // mqk_stage
  add_stage(2 * kBetaStageStride * sizeof(__nv_bfloat16), false);  // beta_act_stage
  constexpr int kGtStages =
      (UseTmaInputs && kUseTmaGtLate &&
       (use_kr_tma_lookahead<true>() || use_kr_tma_grouped<true>()))
      ? kr_tma_stage_count<true>()
      : 2;
  add_stage(kGtStages * kD * sizeof(__nv_bfloat16), kUseTmaGtLate);  // gt_stage
  add(kUTileElems * sizeof(__nv_bfloat16));     // u_tile
  if constexpr (UseTmaInputs && kUseTmaOut) {
    add_out_stage(2 * kTileElems * sizeof(__nv_bfloat16));  // out_stage
  }
  if constexpr (UseTmaInputs) {
    constexpr int kBarrierCount = tma_barrier_count<true>();
    add(kBarrierCount * sizeof(uint64_t));       // TMA input-stage barriers
  }
  return (bytes + 15u) & ~size_t(15u);
}

template <int FixedSplits>
size_t fixed_split_recurrence_smem_bytes() {
  static_assert(kStateRowBlocks % FixedSplits == 0, "fixed split must divide state rows");
  constexpr int kStateRowBlocksPerSplit = kStateRowBlocks / FixedSplits;
  constexpr int kSplitStateElems =
      kStateRowBlocksPerSplit * (kD / kChunk) * kStateTileElems;
  size_t bytes = 0;
  auto add = [&bytes](size_t n) {
    bytes = (bytes + 15u) & ~size_t(15u);
    bytes += n;
  };
  add(kSplitStateElems * sizeof(__nv_bfloat16));  // state
  add(2 * kTileElems * sizeof(__nv_bfloat16));    // kd_stage
  add(2 * kTileElems * sizeof(__nv_bfloat16));    // qd_stage
  add(2 * kTileElems * sizeof(__nv_bfloat16));    // kr_stage
  add(2 * kVStageElems * sizeof(__nv_bfloat16));  // v_stage
  add(2 * kLmStageElems * sizeof(__nv_bfloat16)); // inv_stage
  add(2 * kLmStageElems * sizeof(__nv_bfloat16)); // mqk_stage
  add(2 * kChunk * sizeof(__nv_bfloat16));        // beta_act_stage
  add(2 * kD * sizeof(__nv_bfloat16));            // gt_stage
  add(kUTileElems * sizeof(__nv_bfloat16));       // u_tile
  return (bytes + 15u) & ~size_t(15u);
}

void check_common(
    torch::Tensor const& q,
    torch::Tensor const& k,
    torch::Tensor const& v,
    torch::Tensor const& g,
    torch::Tensor const& beta,
    torch::Tensor const& out,
    torch::Tensor const& workspace,
    torch::Tensor const& a_log,
    torch::Tensor const& dt_bias) {
  TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && g.is_cuda() &&
                  beta.is_cuda() && out.is_cuda() && workspace.is_cuda() &&
                  a_log.is_cuda() && dt_bias.is_cuda(),
              "all tensors must be CUDA tensors");
  int device = q.get_device();
  TORCH_CHECK(k.get_device() == device && v.get_device() == device &&
                  g.get_device() == device && beta.get_device() == device &&
                  out.get_device() == device && workspace.get_device() == device &&
                  a_log.get_device() == device && dt_bias.get_device() == device,
              "all tensors must be on the same CUDA device");
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous() &&
                  g.is_contiguous() && beta.is_contiguous() &&
                  out.is_contiguous() && workspace.is_contiguous() &&
                  a_log.is_contiguous() && dt_bias.is_contiguous(),
              "all tensors must be contiguous");
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && k.dtype() == torch::kBFloat16 &&
                  v.dtype() == torch::kBFloat16 && g.dtype() == torch::kBFloat16 &&
                  beta.dtype() == torch::kBFloat16 && out.dtype() == torch::kBFloat16,
              "q, k, v, g, beta, and out must be bfloat16");
  TORCH_CHECK(a_log.dtype() == torch::kFloat32, "A_log must be float32");
  TORCH_CHECK(dt_bias.dtype() == torch::kFloat32, "dt_bias must be float32");
  TORCH_CHECK(q.dim() == 4 && k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
                  g.sizes() == q.sizes() && out.sizes() == q.sizes(),
              "q, k, v, g, and out must share shape [B, T, H, D]");
  TORCH_CHECK(beta.dim() == 3 && beta.size(0) == q.size(0) &&
                  beta.size(1) == q.size(1) && beta.size(2) == q.size(2),
              "beta must be [B, T, H]");
  TORCH_CHECK(q.size(3) == kD, "only D=128 is supported");
  TORCH_CHECK(a_log.dim() == 1 && a_log.size(0) == q.size(2),
              "A_log must be [H]");
  TORCH_CHECK(dt_bias.dim() == 2 && dt_bias.size(0) == q.size(2) &&
	                  dt_bias.size(1) == kD,
	              "dt_bias must be [H, 128]");
}

template <class Kernel>
void configure_cuda_kernel(Kernel kernel, size_t smem_bytes) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(smem_bytes)));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutMaxShared));
}

template <class Kernel>
void configure_cuda_kernel_default_carveout(Kernel kernel, size_t smem_bytes) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      int(smem_bytes)));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel,
      cudaFuncAttributePreferredSharedMemoryCarveout,
      cudaSharedmemCarveoutDefault));
}

template <
    bool IsVarlen,
    bool FullTiles,
    bool UseTmaInputs,
    bool HasStateIn,
    bool HasStateOut,
    bool StateFP32>
void configure_recurrence_state(size_t k2_smem, size_t k2_tma_smem) {
  if constexpr (UseTmaInputs) {
    if constexpr (kUseKrOnlyTmaAbi) {
      configure_cuda_kernel(
          ptx_flash_kda_tma_recurrence_kr_kernel<
              IsVarlen,
              FullTiles,
              HasStateIn,
              HasStateOut,
              StateFP32>,
          k2_tma_smem);
    } else {
      configure_cuda_kernel(
          ptx_flash_kda_tma_recurrence_kernel<
              IsVarlen,
              FullTiles,
              true,
              HasStateIn,
              HasStateOut,
              StateFP32>,
          k2_tma_smem);
    }
  } else {
    configure_cuda_kernel(
        ptx_flash_kda_tma_recurrence_notma_kernel<
            IsVarlen,
            FullTiles,
            HasStateIn,
            HasStateOut,
            StateFP32>,
        k2_smem);
  }
}

template <bool IsVarlen, bool FullTiles, bool UseTmaInputs>
void configure_recurrence_one(size_t k2_smem, size_t k2_tma_smem) {
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, false, false, false>(
      k2_smem, k2_tma_smem);
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, true, true, true>(
      k2_smem, k2_tma_smem);
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, true, false, true>(
      k2_smem, k2_tma_smem);
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, false, true, true>(
      k2_smem, k2_tma_smem);
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, true, true, false>(
      k2_smem, k2_tma_smem);
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, true, false, false>(
      k2_smem, k2_tma_smem);
  configure_recurrence_state<IsVarlen, FullTiles, UseTmaInputs, false, true, false>(
      k2_smem, k2_tma_smem);
}

template <
    int MinBlocksPerSm,
    bool IsVarlen,
    bool FullTiles,
    bool UseStaticState,
    bool HasStateIn,
    bool HasStateOut,
    bool StateFP32>
void configure_recurrence_legacy_state(size_t k2_smem, bool default_carveout) {
  auto kernel =
      ptx_flash_kda_tma_recurrence_legacy_kernel<
          MinBlocksPerSm,
          IsVarlen,
          FullTiles,
          UseStaticState,
          HasStateIn,
          HasStateOut,
          StateFP32>;
  if (default_carveout) {
    configure_cuda_kernel_default_carveout(kernel, k2_smem);
  } else {
    configure_cuda_kernel(kernel, k2_smem);
  }
}

template <int MinBlocksPerSm, bool IsVarlen, bool FullTiles>
void configure_recurrence_legacy_one(size_t k2_smem, bool default_carveout = false) {
  configure_recurrence_legacy_state<
      MinBlocksPerSm, IsVarlen, FullTiles, false, false, false, false>(
      k2_smem, default_carveout);
  configure_recurrence_legacy_state<
      MinBlocksPerSm, IsVarlen, FullTiles, true, false, false, false>(
      k2_smem, default_carveout);
}

void configure_kernel_attributes_once(
    size_t k1_smem,
    size_t k2_smem,
    size_t k2_tma_smem,
    size_t k2_tma_compact_smem,
    size_t k2_legacy_compact_smem,
    size_t k2_split_default_smem,
    size_t k2_split_h32_smem) {
  static std::once_flag configured;
  std::call_once(configured, [=]() {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(k1_smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<true, false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(k1_smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<true, false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(k1_smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(k1_smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<false, false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(k1_smem)));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<false, false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        ptx_flash_kda_tma_prepare_kernel<false, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(k1_smem)));
	    C10_CUDA_CHECK(cudaFuncSetAttribute(
	        ptx_flash_kda_tma_prepare_kernel<false, true>,
	        cudaFuncAttributePreferredSharedMemoryCarveout,
	        cudaSharedmemCarveoutMaxShared));
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, true, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, true, false, true>,
	        k1_smem);
	    configure_cuda_kernel_default_carveout(
	        ptx_flash_kda_tma_prepare_kernel<false, false, true, true>,
	        k1_smem);
	    configure_cuda_kernel_default_carveout(
	        ptx_flash_kda_tma_prepare_kernel<false, true, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, true, true, true, false, true, false>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, true, false, true, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, true, true, true, false, true, false>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, true, false, true, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, false, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, false, false, true, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, true, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<true, true, false, true, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, false, false, false, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, false, false, true, true>,
	        k1_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_prepare_kernel<false, true, false, false, true>,
	        k1_smem);
		    configure_cuda_kernel(
		        ptx_flash_kda_tma_prepare_kernel<false, true, false, true, true>,
		        k1_smem);
	    configure_recurrence_one<true, false, true>(k2_smem, k2_tma_smem);
	    configure_cuda_kernel(
	        ptx_flash_kda_tma_recurrence_kernel<true, false, true, true, true, false, true>,
	        k2_tma_smem);
	    configure_recurrence_one<false, true, true>(k2_smem, k2_tma_smem);
    configure_cuda_kernel(ptx_flash_kda_tma_recurrence_compact_kernel<>, k2_tma_compact_smem);
    configure_cuda_kernel(
        ptx_flash_kda_tma_recurrence_compact_kernel<true, true, false>,
        k2_tma_compact_smem);
    configure_recurrence_legacy_one<2, false, false>(k2_smem);
    configure_recurrence_legacy_one<2, false, true>(k2_smem);
    configure_recurrence_legacy_one<1, false, true>(k2_smem, true);
    configure_cuda_kernel_default_carveout(
        ptx_flash_kda_tma_recurrence_legacy_kernel<
            1, false, true, false, false, false, false, true>,
        k2_legacy_compact_smem);
    configure_cuda_kernel_default_carveout(
        ptx_flash_kda_tma_recurrence_legacy_kernel<
            1, false, true, false, false, false, false, true, true, true>,
        k2_legacy_compact_smem);
    configure_cuda_kernel_default_carveout(
        ptx_flash_kda_tma_recurrence_legacy_kernel<
            1, false, true, false, false, false, false, true, true, true, true>,
        k2_legacy_compact_smem);
    configure_cuda_kernel_default_carveout(
        ptx_flash_kda_tma_recurrence_fixed_split_kernel<kFixedRecurrenceSplitsDefault>,
        k2_split_default_smem);
    configure_cuda_kernel(
        ptx_flash_kda_tma_recurrence_fixed_split_kernel<kFixedRecurrenceSplitsH32>,
        k2_split_h32_smem);
    configure_cuda_kernel(
        ptx_flash_kda_tma_recurrence_fixed_split_kernel<kFixedRecurrenceSplitsH32, true>,
        k2_split_h32_smem);
    configure_recurrence_legacy_one<2, true, false>(k2_smem);
  });
}

template <
    bool IsVarlen,
    bool FullTiles,
    bool UseTmaInputs,
    bool HasStateIn,
    bool HasStateOut,
    bool StateFP32>
void launch_recurrence_selected(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    __nv_bfloat16 const* v,
    __nv_bfloat16 const* initial_bf16,
    float const* initial_fp32,
    __nv_bfloat16* final_bf16,
    float* final_fp32,
    __nv_bfloat16* out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* cu_seqlens,
    int total_tiles,
    TmaInputMaps tma_maps) {
  if constexpr (UseTmaInputs) {
    if constexpr (kUseKrOnlyTmaAbi) {
      ptx_flash_kda_tma_recurrence_kr_kernel<
          IsVarlen,
          FullTiles,
          HasStateIn,
          HasStateOut,
          StateFP32><<<grid, block, smem_bytes, stream>>>(
          v,
          initial_bf16,
          initial_fp32,
          final_bf16,
          final_fp32,
          out,
          ws,
          total_t,
          h_count,
          n_seq,
          cu_seqlens,
          total_tiles,
          tma_maps.kr);
    } else {
      ptx_flash_kda_tma_recurrence_kernel<
          IsVarlen,
          FullTiles,
          true,
          HasStateIn,
          HasStateOut,
          StateFP32><<<grid, block, smem_bytes, stream>>>(
          v,
          initial_bf16,
          initial_fp32,
          final_bf16,
          final_fp32,
          out,
          ws,
          total_t,
          h_count,
          n_seq,
          cu_seqlens,
          total_tiles,
          tma_maps);
    }
  } else {
    ptx_flash_kda_tma_recurrence_notma_kernel<
        IsVarlen,
        FullTiles,
        HasStateIn,
        HasStateOut,
        StateFP32><<<grid, block, smem_bytes, stream>>>(
        v,
        initial_bf16,
        initial_fp32,
        final_bf16,
        final_fp32,
        out,
        ws,
        total_t,
        h_count,
        n_seq,
        cu_seqlens,
        total_tiles);
  }
}

template <bool IsVarlen, bool FullTiles, bool UseTmaInputs>
void launch_recurrence_by_state(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    __nv_bfloat16 const* v,
    __nv_bfloat16 const* initial_bf16,
    float const* initial_fp32,
    __nv_bfloat16* final_bf16,
    float* final_fp32,
    __nv_bfloat16* out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* cu_seqlens,
    int total_tiles,
    TmaInputMaps tma_maps,
    bool has_state_in,
    bool has_state_out,
    bool state_fp32) {
  if (!has_state_in && !has_state_out) {
    launch_recurrence_selected<
        IsVarlen, FullTiles, UseTmaInputs, false, false, false>(
        grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
        final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
        total_tiles, tma_maps);
  } else if (state_fp32) {
    if (has_state_in && has_state_out) {
      launch_recurrence_selected<
          IsVarlen, FullTiles, UseTmaInputs, true, true, true>(
          grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
          final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
          total_tiles, tma_maps);
    } else if (has_state_in) {
      launch_recurrence_selected<
          IsVarlen, FullTiles, UseTmaInputs, true, false, true>(
          grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
          final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
          total_tiles, tma_maps);
    } else {
      launch_recurrence_selected<
          IsVarlen, FullTiles, UseTmaInputs, false, true, true>(
          grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
          final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
          total_tiles, tma_maps);
    }
  } else {
    if (has_state_in && has_state_out) {
      launch_recurrence_selected<
          IsVarlen, FullTiles, UseTmaInputs, true, true, false>(
          grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
          final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
          total_tiles, tma_maps);
    } else if (has_state_in) {
      launch_recurrence_selected<
          IsVarlen, FullTiles, UseTmaInputs, true, false, false>(
          grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
          final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
          total_tiles, tma_maps);
    } else {
      launch_recurrence_selected<
          IsVarlen, FullTiles, UseTmaInputs, false, true, false>(
          grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
          final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
          total_tiles, tma_maps);
    }
  }
}

template <
    bool IsVarlen,
    bool FullTiles,
    int MinBlocksPerSm,
    bool UseStaticState,
    bool HasStateIn,
    bool HasStateOut,
    bool StateFP32>
void launch_recurrence_legacy_selected(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    __nv_bfloat16 const* v,
    __nv_bfloat16 const* initial_bf16,
    float const* initial_fp32,
    __nv_bfloat16* final_bf16,
    float* final_fp32,
    __nv_bfloat16* out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* cu_seqlens,
    int total_tiles,
    bool has_state_in,
    bool has_state_out,
    bool state_fp32) {
  ptx_flash_kda_tma_recurrence_legacy_kernel<
      MinBlocksPerSm,
      IsVarlen,
      FullTiles,
      UseStaticState,
      HasStateIn,
      HasStateOut,
      StateFP32>
      <<<grid, block, smem_bytes, stream>>>(
        v,
        initial_bf16,
        initial_fp32,
        final_bf16,
        final_fp32,
        out,
        ws,
        total_t,
        h_count,
        n_seq,
        cu_seqlens,
        total_tiles,
        has_state_in,
        has_state_out,
        state_fp32);
}

template <bool IsVarlen, bool FullTiles, int MinBlocksPerSm = 2>
void launch_recurrence_legacy(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    __nv_bfloat16 const* v,
    __nv_bfloat16 const* initial_bf16,
    float const* initial_fp32,
    __nv_bfloat16* final_bf16,
    float* final_fp32,
    __nv_bfloat16* out,
    WorkspacePtrs ws,
    int total_t,
    int h_count,
    int n_seq,
    int64_t const* cu_seqlens,
    int total_tiles,
    bool has_state_in,
    bool has_state_out,
    bool state_fp32) {
  if (!has_state_in && !has_state_out) {
    launch_recurrence_legacy_selected<
        IsVarlen, FullTiles, MinBlocksPerSm, true, false, false, false>(
        grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
        final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
        total_tiles, has_state_in, has_state_out, state_fp32);
  } else {
    launch_recurrence_legacy_selected<
        IsVarlen, FullTiles, MinBlocksPerSm, false, false, false, false>(
        grid, block, smem_bytes, stream, v, initial_bf16, initial_fp32,
        final_bf16, final_fp32, out, ws, total_t, h_count, n_seq, cu_seqlens,
        total_tiles, has_state_in, has_state_out, state_fp32);
  }
}

}  // namespace

int64_t get_workspace_size(int64_t total_t, int64_t h, int64_t n_seq) {
  return get_workspace_size_impl(total_t, h, n_seq);
}

void fwd_impl(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    double scale,
    torch::Tensor out,
    torch::Tensor workspace,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
	    double lower_bound,
	    std::optional<torch::Tensor> initial_state,
	    std::optional<torch::Tensor> final_state,
	    std::optional<torch::Tensor> cu_seqlens,
	    bool use_tma_varlen,
	    bool use_tma_recurrence_varlen,
	    bool use_varlen_split_recurrence) {
  check_common(q, k, v, g, beta, out, workspace, a_log, dt_bias);
  c10::cuda::CUDAGuard device_guard(q.device());

  int64_t b = q.size(0);
  int64_t t = q.size(1);
  int64_t h = q.size(2);
  int64_t total_t = b * t;

  bool is_varlen = cu_seqlens.has_value();
  int64_t n_seq = b;
  int64_t const* cu_ptr = nullptr;
	  if (is_varlen) {
    TORCH_CHECK(b == 1, "B must be 1 when cu_seqlens is provided");
    auto const& cu = *cu_seqlens;
    TORCH_CHECK(cu.is_cuda() && cu.is_contiguous() && cu.dtype() == torch::kLong &&
                    cu.dim() == 1 && cu.numel() >= 2,
                "cu_seqlens must be a contiguous CUDA int64 vector");
	    TORCH_CHECK(cu.get_device() == q.get_device(),
	                "cu_seqlens must be on the same CUDA device as q");
	    n_seq = cu.numel() - 1;
	    cu_ptr = cu.data_ptr<int64_t>();
	  }

  bool has_state_in = initial_state.has_value();
  bool has_state_out = final_state.has_value();
  bool state_fp32 = false;
  if (has_state_in) {
    auto const& st = *initial_state;
    TORCH_CHECK(st.is_cuda() && st.is_contiguous(), "initial_state must be contiguous CUDA");
    TORCH_CHECK(st.get_device() == q.get_device(),
                "initial_state must be on the same CUDA device as q");
    TORCH_CHECK(st.dtype() == torch::kBFloat16 || st.dtype() == torch::kFloat32,
                "initial_state must be bf16 or fp32");
    TORCH_CHECK(st.dim() == 4 && st.size(0) == n_seq && st.size(1) == h &&
                    st.size(2) == kD && st.size(3) == kD,
                "initial_state must be [N, H, 128, 128]");
    state_fp32 = st.dtype() == torch::kFloat32;
  }
  if (has_state_out) {
    auto const& st = *final_state;
    TORCH_CHECK(st.is_cuda() && st.is_contiguous(), "final_state must be contiguous CUDA");
    TORCH_CHECK(st.get_device() == q.get_device(),
                "final_state must be on the same CUDA device as q");
    TORCH_CHECK(st.dtype() == torch::kBFloat16 || st.dtype() == torch::kFloat32,
                "final_state must be bf16 or fp32");
    TORCH_CHECK(st.dim() == 4 && st.size(0) == n_seq && st.size(1) == h &&
                    st.size(2) == kD && st.size(3) == kD,
                "final_state must be [N, H, 128, 128]");
    if (has_state_in) {
      TORCH_CHECK(initial_state->dtype() == st.dtype(),
                  "initial_state and final_state dtype must match");
    }
    state_fp32 = state_fp32 || st.dtype() == torch::kFloat32;
  }

	  int64_t total_tiles = is_varlen
	      ? total_tiles_upper(total_t, n_seq)
	      : n_seq * ((t + kChunk - 1) / kChunk);
  int64_t required_workspace = get_workspace_size_impl(total_t, h, n_seq);
  TORCH_CHECK(workspace.numel() >= required_workspace,
              "workspace is too small for FlashKDA PTX forward");

  auto ws = workspace_ptrs(workspace.data_ptr(), int(h), int(total_tiles), int(n_seq));
  auto stream = at::cuda::getCurrentCUDAStream();
  CU_CHECK(cuInit(0));
  TmaMapArena tma_map_arena{ws.tma_maps, stream};

  size_t k1_smem = prepare_smem_bytes<false, false>();
  size_t k1_tma_store_smem = prepare_smem_bytes<false, true>();
  size_t k1_tma_input_smem = prepare_smem_bytes<true, false>();
  size_t k1_tma_input_store_smem = prepare_smem_bytes<true, true>();
  size_t k2_smem = recurrence_smem_bytes<false>();
  size_t k2_tma_smem = recurrence_smem_bytes<true>();
  size_t k2_tma_compact_smem =
      k2_tma_smem - (kStateElems - kCompactStateElems) * sizeof(__nv_bfloat16);
  size_t k2_legacy_compact_smem =
      k2_smem - (kStateElems - kCompactStateElems) * sizeof(__nv_bfloat16);
  size_t k2_split_default_smem =
      fixed_split_recurrence_smem_bytes<kFixedRecurrenceSplitsDefault>();
  size_t k2_split_h32_smem =
      fixed_split_recurrence_smem_bytes<kFixedRecurrenceSplitsH32>();
  size_t k1_attr_smem = k1_smem;
  k1_attr_smem = k1_attr_smem > k1_tma_store_smem ? k1_attr_smem : k1_tma_store_smem;
  k1_attr_smem = k1_attr_smem > k1_tma_input_smem ? k1_attr_smem : k1_tma_input_smem;
  k1_attr_smem =
      k1_attr_smem > k1_tma_input_store_smem ? k1_attr_smem : k1_tma_input_store_smem;
  configure_kernel_attributes_once(
      k1_attr_smem, k2_smem, k2_tma_smem, k2_tma_compact_smem, k2_legacy_compact_smem,
      k2_split_default_smem, k2_split_h32_smem);

  dim3 grid_prepare{static_cast<unsigned int>(total_tiles), static_cast<unsigned int>(h)};
  dim3 block_prepare(kThreads);
  if (is_varlen) {
    constexpr int kPrepareMetaThreads = 256;
    int prepare_meta_blocks = (int(total_tiles) + kPrepareMetaThreads - 1) / kPrepareMetaThreads;
    ptx_flash_kda_prepare_tile_meta_kernel<<<prepare_meta_blocks, kPrepareMetaThreads, 0, stream>>>(
        ws.prepare_tile_meta,
        ws.prepare_full_tile_meta,
        ws.prepare_tail_tile_meta,
        ws.sequence_meta,
        int(total_t),
        int(n_seq),
        cu_ptr,
        int(total_tiles));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  float scale_f = float(scale);
	  bool full_fixed_tiles = !is_varlen && (t % kChunk) == 0;
  TmaInputMaps tma_maps{
      nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr};
	  if (kUseTmaKr && use_tma_varlen && (is_varlen || full_fixed_tiles)) {
    tma_maps = make_tma_input_maps(tma_map_arena, ws, int(h), int(total_tiles));
    if constexpr (kUseTmaV) {
      if (full_fixed_tiles) {
        tma_maps.v = tma_map_arena.add(
            reinterpret_cast<__nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            int(total_t),
            TmaMapKind::Output3D,
            int(h));
      }
    }
    if constexpr (kUseTmaOut) {
      tma_maps.out = tma_map_arena.add(
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          int(total_t),
          TmaMapKind::Output3D,
          int(h));
	    }
	  }
  CUtensorMap const* q_prepare_map = nullptr;
  CUtensorMap const* k_prepare_map = nullptr;
  CUtensorMap const* g_prepare_map = nullptr;
  if constexpr (kUseTmaPrepareInputLoad) {
    if (use_tma_varlen && (is_varlen || full_fixed_tiles)) {
      q_prepare_map = tma_map_arena.add(
          reinterpret_cast<__nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
          int(total_t),
          TmaMapKind::Output3D,
          int(h));
      k_prepare_map = tma_map_arena.add(
          reinterpret_cast<__nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
          int(total_t),
          TmaMapKind::Output3D,
          int(h));
      g_prepare_map = tma_map_arena.add(
          reinterpret_cast<__nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
          int(total_t),
          TmaMapKind::Output3D,
          int(h));
    }
  }
  bool use_tma_prepare_kr_store =
      kUseTmaPrepareKrStore && use_tma_varlen &&
      (is_varlen || full_fixed_tiles) && tma_maps.kr != nullptr &&
      (!kUseTmaPrepareKdQdStore ||
      (tma_maps.kd != nullptr && tma_maps.qd != nullptr)) &&
      (!kUseTmaPrepareGtStore || tma_maps.gt != nullptr) &&
      (!kUseTmaPrepareLmStore ||
       (tma_maps.inv != nullptr && tma_maps.mqk != nullptr));
  bool use_tma_prepare_input_load =
      kUseTmaPrepareInputLoad && use_tma_varlen &&
      q_prepare_map != nullptr && k_prepare_map != nullptr && g_prepare_map != nullptr;
  tma_map_arena.upload();
#define LAUNCH_PREPARE(SCALE_ONE, IS_VARLEN, FULL_TILES, USE_TMA_STORE, USE_TMA_INPUT, SMEM_BYTES, KD_MAP, QD_MAP, KR_MAP, GT_MAP, INV_MAP, MQK_MAP, Q_MAP, K_MAP, G_MAP) \
  ptx_flash_kda_tma_prepare_kernel<SCALE_ONE, IS_VARLEN, FULL_TILES, USE_TMA_STORE, USE_TMA_INPUT> \
      <<<grid_prepare, block_prepare, SMEM_BYTES, stream>>>( \
          reinterpret_cast<__nv_bfloat16 const*>(q.data_ptr<at::BFloat16>()), \
          reinterpret_cast<__nv_bfloat16 const*>(k.data_ptr<at::BFloat16>()), \
          reinterpret_cast<__nv_bfloat16 const*>(g.data_ptr<at::BFloat16>()), \
          reinterpret_cast<__nv_bfloat16 const*>(beta.data_ptr<at::BFloat16>()), \
          a_log.data_ptr<float>(), \
          dt_bias.data_ptr<float>(), \
          ws, \
          scale_f, \
          float(lower_bound * kLog2e), \
          int(total_t), \
          int(h), \
          int(n_seq), \
          cu_ptr, \
          int(total_tiles), \
          KD_MAP, \
          QD_MAP, \
          KR_MAP, \
          GT_MAP, \
          INV_MAP, \
          MQK_MAP, \
          Q_MAP, \
          K_MAP, \
          G_MAP)
#define LAUNCH_PREPARE_SELECTED(SCALE_ONE, IS_VARLEN, FULL_TILES, USE_TMA_STORE, KD_MAP, QD_MAP, KR_MAP, GT_MAP, INV_MAP, MQK_MAP) \
	do { \
	    if (use_tma_prepare_input_load) { \
	      LAUNCH_PREPARE( \
	          SCALE_ONE, IS_VARLEN, FULL_TILES, USE_TMA_STORE, true, \
	          (USE_TMA_STORE ? k1_tma_input_store_smem : k1_tma_input_smem), \
	          KD_MAP, QD_MAP, KR_MAP, GT_MAP, INV_MAP, MQK_MAP, q_prepare_map, k_prepare_map, g_prepare_map); \
	    } else { \
	      LAUNCH_PREPARE( \
	          SCALE_ONE, IS_VARLEN, FULL_TILES, USE_TMA_STORE, false, \
	          (USE_TMA_STORE ? k1_tma_store_smem : k1_smem), \
	          KD_MAP, QD_MAP, KR_MAP, GT_MAP, INV_MAP, MQK_MAP, nullptr, nullptr, nullptr); \
	    } \
	  } while (0)
#define LAUNCH_COMPACT_VARLEN_PREPARE(SCALE_ONE, FULL_TILES, COMPACT_FULL, COMPACT_TAIL, GRID) \
  ptx_flash_kda_tma_prepare_kernel< \
      SCALE_ONE, true, FULL_TILES, true, false, COMPACT_FULL, COMPACT_TAIL> \
      <<<GRID, block_prepare, k1_tma_store_smem, stream>>>( \
          reinterpret_cast<__nv_bfloat16 const*>(q.data_ptr<at::BFloat16>()), \
          reinterpret_cast<__nv_bfloat16 const*>(k.data_ptr<at::BFloat16>()), \
          reinterpret_cast<__nv_bfloat16 const*>(g.data_ptr<at::BFloat16>()), \
          reinterpret_cast<__nv_bfloat16 const*>(beta.data_ptr<at::BFloat16>()), \
          a_log.data_ptr<float>(), dt_bias.data_ptr<float>(), ws, scale_f, \
          float(lower_bound * kLog2e), int(total_t), int(h), int(n_seq), cu_ptr, \
          int(total_tiles), tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, \
          tma_maps.inv, tma_maps.mqk, nullptr, nullptr, nullptr)

  if (is_varlen && int(n_seq) == 8 && total_t >= kChunk &&
      use_tma_prepare_kr_store && !use_tma_prepare_input_load) {
    dim3 grid_prepare_full{static_cast<unsigned int>(total_t / kChunk), static_cast<unsigned int>(h)};
    dim3 grid_prepare_tail{static_cast<unsigned int>(n_seq), static_cast<unsigned int>(h)};
    if (scale_f == 1.0f) {
      LAUNCH_COMPACT_VARLEN_PREPARE(true, true, true, false, grid_prepare_full);
      LAUNCH_COMPACT_VARLEN_PREPARE(true, false, false, true, grid_prepare_tail);
    } else {
      LAUNCH_COMPACT_VARLEN_PREPARE(false, true, true, false, grid_prepare_full);
      LAUNCH_COMPACT_VARLEN_PREPARE(false, false, false, true, grid_prepare_tail);
    }
  } else if (scale_f == 1.0f && !is_varlen) {
    if (full_fixed_tiles && use_tma_prepare_kr_store) {
      LAUNCH_PREPARE_SELECTED(true, false, true, true, tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, tma_maps.inv, tma_maps.mqk);
    } else if (full_fixed_tiles) {
      LAUNCH_PREPARE_SELECTED(true, false, true, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else if (use_tma_prepare_kr_store) {
      LAUNCH_PREPARE_SELECTED(true, false, false, true, tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, tma_maps.inv, tma_maps.mqk);
    } else {
      LAUNCH_PREPARE_SELECTED(true, false, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  } else if (scale_f == 1.0f) {
    if (use_tma_prepare_kr_store) {
      LAUNCH_PREPARE_SELECTED(true, true, false, true, tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, tma_maps.inv, tma_maps.mqk);
    } else {
      LAUNCH_PREPARE_SELECTED(true, true, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  } else if (!is_varlen) {
    if (full_fixed_tiles && use_tma_prepare_kr_store) {
      LAUNCH_PREPARE_SELECTED(false, false, true, true, tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, tma_maps.inv, tma_maps.mqk);
    } else if (full_fixed_tiles) {
      LAUNCH_PREPARE_SELECTED(false, false, true, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else if (use_tma_prepare_kr_store) {
      LAUNCH_PREPARE_SELECTED(false, false, false, true, tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, tma_maps.inv, tma_maps.mqk);
    } else {
      LAUNCH_PREPARE_SELECTED(false, false, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  } else {
    if (use_tma_prepare_kr_store) {
      LAUNCH_PREPARE_SELECTED(false, true, false, true, tma_maps.kd, tma_maps.qd, tma_maps.kr, tma_maps.gt, tma_maps.inv, tma_maps.mqk);
    } else {
      LAUNCH_PREPARE_SELECTED(false, true, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  }
#undef LAUNCH_PREPARE_SELECTED
#undef LAUNCH_COMPACT_VARLEN_PREPARE
#undef LAUNCH_PREPARE
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  __nv_bfloat16 const* initial_bf16 = nullptr;
  float const* initial_fp32 = nullptr;
  __nv_bfloat16* final_bf16 = nullptr;
  float* final_fp32 = nullptr;
  if (has_state_in) {
    if (state_fp32) {
      initial_fp32 = initial_state->data_ptr<float>();
    } else {
      initial_bf16 = reinterpret_cast<__nv_bfloat16 const*>(
          initial_state->data_ptr<at::BFloat16>());
    }
  }
  if (has_state_out) {
    if (state_fp32) {
      final_fp32 = final_state->data_ptr<float>();
    } else {
      final_bf16 = reinterpret_cast<__nv_bfloat16*>(
          final_state->data_ptr<at::BFloat16>());
    }
  }

  bool use_tma_recurrence =
      use_tma_varlen && use_tma_recurrence_varlen && kUseTmaKrRecurrence &&
      (is_varlen ||
       (full_fixed_tiles && state_fp32 && int(h) >= 64 && int(n_seq) > 1));
  bool use_fixed_recurrence_split =
      full_fixed_tiles && kUseFixedRecurrenceSplit && (int(n_seq) * int(h) <= 64);
  dim3 grid_recur{static_cast<unsigned int>(n_seq), static_cast<unsigned int>(h)};
  dim3 block_recur(use_tma_recurrence && kUseDualColRecurrence ? 160 : kThreads);
  auto const* v_bf16 = reinterpret_cast<__nv_bfloat16 const*>(v.data_ptr<at::BFloat16>());
  auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  if (is_varlen && use_tma_recurrence) {
    grid_recur = dim3{
        static_cast<unsigned int>(h),
        static_cast<unsigned int>(n_seq)};
    if (int(h) == 96 && int(n_seq) == 8 &&
        ((!has_state_in && !has_state_out) ||
         (has_state_in && has_state_out && !state_fp32))) {
      if (has_state_in) {
        ptx_flash_kda_tma_recurrence_compact_kernel<true, true, false><<<
            grid_recur, block_recur, k2_tma_compact_smem, stream>>>(
            v_bf16,
            initial_bf16,
            initial_fp32,
            final_bf16,
            final_fp32,
            out_bf16,
            ws,
            int(total_t),
            int(h),
            int(n_seq),
            cu_ptr,
            int(total_tiles),
            tma_maps);
      } else {
        ptx_flash_kda_tma_recurrence_compact_kernel<><<<
            grid_recur, block_recur, k2_tma_compact_smem, stream>>>(
          v_bf16,
          initial_bf16,
          initial_fp32,
          final_bf16,
          final_fp32,
          out_bf16,
          ws,
          int(total_t),
          int(h),
          int(n_seq),
          cu_ptr,
          int(total_tiles),
          tma_maps);
      }
      C10_CUDA_KERNEL_LAUNCH_CHECK();
		    } else if ((int(h) == 64 || int(h) == 96) &&
		               has_state_in && has_state_out && !state_fp32) {
	      ptx_flash_kda_tma_recurrence_kernel<true, false, true, true, true, false, true><<<
	          grid_recur, block_recur, k2_tma_smem, stream>>>(
	          v_bf16,
	          initial_bf16,
	          initial_fp32,
	          final_bf16,
	          final_fp32,
	          out_bf16,
	          ws,
	          int(total_t),
	          int(h),
	          int(n_seq),
	          cu_ptr,
	          int(total_tiles),
	          tma_maps);
	      C10_CUDA_KERNEL_LAUNCH_CHECK();
	    } else {
	      launch_recurrence_by_state<true, false, true>(
        grid_recur,
        block_recur,
        k2_tma_smem,
        stream,
        v_bf16,
        initial_bf16,
        initial_fp32,
        final_bf16,
        final_fp32,
        out_bf16,
        ws,
        int(total_t),
        int(h),
        int(n_seq),
        cu_ptr,
        int(total_tiles),
        tma_maps,
        has_state_in,
        has_state_out,
        state_fp32);
    }
  } else if (is_varlen && use_varlen_split_recurrence && int(h) == 32) {
    dim3 grid_recur_split{
        static_cast<unsigned int>(n_seq),
        static_cast<unsigned int>(h),
        static_cast<unsigned int>(kFixedRecurrenceSplitsH32)};
    ptx_flash_kda_tma_recurrence_fixed_split_kernel<kFixedRecurrenceSplitsH32, true><<<
        grid_recur_split,
        block_recur,
        k2_split_h32_smem,
        stream>>>(
        v_bf16,
        initial_bf16,
        initial_fp32,
        final_bf16,
        final_fp32,
        out_bf16,
        ws,
        int(total_t),
        int(h),
        int(n_seq),
        cu_ptr,
        int(total_tiles),
        has_state_in,
        has_state_out,
        state_fp32);
  } else if (is_varlen) {
    launch_recurrence_legacy<true, false>(
        grid_recur,
        block_recur,
        k2_smem,
        stream,
        v_bf16,
        initial_bf16,
        initial_fp32,
        final_bf16,
        final_fp32,
        out_bf16,
        ws,
        int(total_t),
        int(h),
        int(n_seq),
        cu_ptr,
        int(total_tiles),
        has_state_in,
        has_state_out,
        state_fp32);
  } else if (full_fixed_tiles) {
    if (use_tma_recurrence) {
      launch_recurrence_by_state<false, true, true>(
          grid_recur,
          block_recur,
          k2_tma_smem,
          stream,
          v_bf16,
          initial_bf16,
          initial_fp32,
          final_bf16,
          final_fp32,
          out_bf16,
          ws,
          int(total_t),
          int(h),
          int(n_seq),
          cu_ptr,
          int(total_tiles),
          tma_maps,
          has_state_in,
          has_state_out,
          state_fp32);
    } else if (use_fixed_recurrence_split) {
      if (int(h) <= 32 && int(n_seq) == 1) {
        dim3 grid_recur_split{
            static_cast<unsigned int>(n_seq),
            static_cast<unsigned int>(h),
            static_cast<unsigned int>(kFixedRecurrenceSplitsH32)};
        ptx_flash_kda_tma_recurrence_fixed_split_kernel<kFixedRecurrenceSplitsH32><<<
            grid_recur_split,
            block_recur,
            k2_split_h32_smem,
            stream>>>(
            v_bf16,
            initial_bf16,
            initial_fp32,
            final_bf16,
            final_fp32,
            out_bf16,
            ws,
            int(total_t),
            int(h),
            int(n_seq),
            nullptr,
            int(total_tiles),
            has_state_in,
            has_state_out,
            state_fp32);
      } else {
        dim3 grid_recur_split{
            static_cast<unsigned int>(n_seq),
            static_cast<unsigned int>(h),
            static_cast<unsigned int>(kFixedRecurrenceSplitsDefault)};
        ptx_flash_kda_tma_recurrence_fixed_split_kernel<kFixedRecurrenceSplitsDefault><<<
            grid_recur_split,
            block_recur,
            k2_split_default_smem,
            stream>>>(
            v_bf16,
            initial_bf16,
            initial_fp32,
            final_bf16,
            final_fp32,
            out_bf16,
            ws,
            int(total_t),
            int(h),
            int(n_seq),
            nullptr,
            int(total_tiles),
            has_state_in,
            has_state_out,
            state_fp32);
      }
    } else {
      if (int(h) == 96 && int(n_seq) == 1 &&
          has_state_in && has_state_out && !state_fp32) {
        ptx_flash_kda_tma_recurrence_legacy_kernel<
            1, false, true, false, false, false, false, true, true, true, true><<<
            grid_recur, dim3(176), k2_legacy_compact_smem, stream>>>(
            v_bf16,
            initial_bf16,
            initial_fp32,
            final_bf16,
            final_fp32,
            out_bf16,
            ws,
            int(total_t),
            int(h),
            int(n_seq),
            cu_ptr,
            int(total_tiles),
            has_state_in,
            has_state_out,
            state_fp32);
      } else if (int(h) == 96 && int(n_seq) == 1) {
        launch_recurrence_legacy<false, true, 1>(
            grid_recur,
            block_recur,
            k2_smem,
            stream,
            v_bf16,
            initial_bf16,
            initial_fp32,
            final_bf16,
            final_fp32,
            out_bf16,
            ws,
            int(total_t),
            int(h),
            int(n_seq),
            cu_ptr,
            int(total_tiles),
            has_state_in,
            has_state_out,
            state_fp32);
      } else {
        launch_recurrence_legacy<false, true>(
            grid_recur,
            block_recur,
            k2_smem,
            stream,
            v_bf16,
            initial_bf16,
            initial_fp32,
            final_bf16,
            final_fp32,
            out_bf16,
            ws,
            int(total_t),
            int(h),
            int(n_seq),
            cu_ptr,
            int(total_tiles),
            has_state_in,
            has_state_out,
            state_fp32);
      }
    }
  } else {
    launch_recurrence_legacy<false, false>(
        grid_recur,
        block_recur,
        k2_smem,
        stream,
        v_bf16,
        initial_bf16,
        initial_fp32,
        final_bf16,
        final_fp32,
        out_bf16,
        ws,
        int(total_t),
        int(h),
        int(n_seq),
        cu_ptr,
        int(total_tiles),
        has_state_in,
        has_state_out,
        state_fp32);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    double scale,
    torch::Tensor out,
    torch::Tensor workspace,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    double lower_bound,
    std::optional<torch::Tensor> initial_state,
    std::optional<torch::Tensor> final_state,
    std::optional<torch::Tensor> cu_seqlens) {
  fwd_impl(
      q,
      k,
      v,
      g,
      beta,
      scale,
      out,
      workspace,
      a_log,
      dt_bias,
      lower_bound,
      initial_state,
      final_state,
      cu_seqlens,
      true,
      true,
      false);
}

void fwd_select(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    double scale,
    torch::Tensor out,
    torch::Tensor workspace,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    double lower_bound,
    std::optional<torch::Tensor> initial_state,
    std::optional<torch::Tensor> final_state,
    std::optional<torch::Tensor> cu_seqlens,
    bool use_tma_varlen) {
  fwd_impl(
      q,
      k,
      v,
      g,
      beta,
      scale,
      out,
      workspace,
      a_log,
      dt_bias,
      lower_bound,
      initial_state,
      final_state,
      cu_seqlens,
	      use_tma_varlen,
	      true,
	      false);
}

void fwd_select_hybrid(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    double scale,
    torch::Tensor out,
    torch::Tensor workspace,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    double lower_bound,
    std::optional<torch::Tensor> initial_state,
    std::optional<torch::Tensor> final_state,
    std::optional<torch::Tensor> cu_seqlens,
    bool use_tma_varlen,
    bool use_tma_recurrence_varlen) {
  fwd_impl(
      q,
      k,
      v,
      g,
      beta,
      scale,
      out,
      workspace,
      a_log,
      dt_bias,
      lower_bound,
      initial_state,
      final_state,
      cu_seqlens,
      use_tma_varlen,
      use_tma_recurrence_varlen,
      false);
}

void fwd_select_varlen_split(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    double scale,
    torch::Tensor out,
    torch::Tensor workspace,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    double lower_bound,
    std::optional<torch::Tensor> initial_state,
    std::optional<torch::Tensor> final_state,
    std::optional<torch::Tensor> cu_seqlens,
    bool use_tma_varlen) {
  fwd_impl(
      q,
      k,
      v,
      g,
      beta,
      scale,
      out,
      workspace,
      a_log,
      dt_bias,
      lower_bound,
      initial_state,
      final_state,
      cu_seqlens,
      use_tma_varlen,
      false,
      true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &fwd, "FlashKDA forward CUDA+PTX");
  m.def("fwd_select", &fwd_select, "FlashKDA forward CUDA+PTX with varlen TMA selection");
  m.def("fwd_select_hybrid", &fwd_select_hybrid, "FlashKDA forward CUDA+PTX with independent varlen TMA recurrence selection");
  m.def("fwd_select_varlen_split", &fwd_select_varlen_split, "FlashKDA forward CUDA+PTX with split varlen recurrence");
  m.def("get_workspace_size", &get_workspace_size, "workspace size in bytes");
}

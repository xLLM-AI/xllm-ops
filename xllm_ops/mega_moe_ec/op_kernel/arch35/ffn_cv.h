/* Copyright 2026 The xLLM Authors. All Rights Reserved. */
#pragma once
#include "gemm.h"
#include "reg_flow.h"

namespace {
namespace ec950 {
namespace ffncv {
// One complete M tail, with one Gate/Up pair per active AIV. The producer's
// AIC also owns the corresponding FC2 N tile and keeps its own K slice in L1.
constexpr uint32_t kM = 256, kK = 128, kN = 192, kL0K = 64;
constexpr uint32_t kMid = ec_dims::kIntermediate;
constexpr uint32_t kCols = kMid / kK;
constexpr uint32_t kRows = 32;
constexpr uint32_t kElems = kRows * kK;
constexpr uint32_t kChunk = kElems * sizeof(Bf16);
constexpr uint32_t kPlane = kM * kK * sizeof(Bf16);
constexpr uint32_t kScratch = 2 * kPlane;
constexpr uint32_t kInputK = 256;
constexpr uint8_t kInputMutex = 23;
constexpr uint16_t kUbReady = 9, kPairReady = 10;
static_assert(kCols * kK == kMid && kCols * kN == modelDim);
static_assert(kK == 2 * kL0K && kM % kRows == 0);
static_assert(kScratch + 2 * kChunk <= 192 * 1024);
static_assert(kScratch == kM * kInputK * sizeof(Bf16));
static_assert(kScratch + 2 * (kM + kK) * kInputK * sizeof(Bf16) <= 512 * 1024);
static_assert(kScratch + 2 * (kM + kN) * kK * sizeof(Bf16) <= 512 * 1024);

CATLASS_DEVICE uint32_t reserveRows(const EcArgs& p, uint32_t count) {
  // Up to two waves per AIC. Both 28C/56V and 32C/64V fit.
  if (p.ep != 8 || (p.workers & 1) || p.workers < kCols || !count) return 0;
  // Each vector lane has two slots. Longer tails wrap the slots and
  // serialize activation with the two destination writes in the last beat.
  const uint32_t tail = (count - 1) % kM + 1;
  return tail <= 2 * kRows ? tail : 0;
}

struct UbTile { uint32_t m, sub, part; };
constexpr AscendC::FixpipeConfig kConfig{AscendC::CO2Layout::ROW_MAJOR, true};
struct ToUb {
  template<class S>
  CATLASS_DEVICE void operator()(const UbTile& dst, const S& src,
                                 uint8_t unit = 0) const {
    using namespace AscendC;
    LocalTensor<Bf16> y(TPosition::VECCALC, dst.part * kPlane, kM * kK);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> param;
    param.mSize = dst.m;
    param.nSize = kK;
    param.srcStride = (dst.m + 15) / 16 * 16;
    param.dstStride = kK;
    param.quantPre = QuantMode_t::F322BF16;
    param.unitFlag = unit;
    param.subBlockId = dst.sub;
    Fixpipe<Bf16, float, kConfig>(y, src.data()[src.layout()(src.coord())], param);
  }
};
// Reuse the first 256 K columns of X in Gate and Up. This 128 KiB slice is
// not released to either vector core until all local projections finish.
template<class A>
struct LoadUncachedX {
  typename TileCopy::template CopyGmToL1A<A> copy;
  template<class D, class S>
  CATLASS_DEVICE void operator()(D& d, const S& src) {
    if (tla::get<1>(src.coord()) != 0) copy(d, src);
  }
};
struct ReadCachedX {
  TileCopy::CopyL1ToL0A copy;
  uint32_t step = 0;
  template<class D, class S>
  CATLASS_DEVICE void operator()(D& d, const S& src) {
    if ((step++ % (modelDim / kL0K)) < kInputK / kL0K) {
      AscendC::LocalTensor<Bf16> x(AscendC::TPosition::A1, 0, kM * kInputK);
      auto cached = tla::MakeTensor(x, src.layout(), src.coord(), Arch::PositionL1{});
      AscendC::Mutex::Lock<PIPE_MTE1>(kInputMutex);
      copy(d, cached);
      AscendC::Mutex::Unlock<PIPE_MTE1>(kInputMutex);
    } else {
      copy(d, src);
    }
  }
};
struct UpCopy : TileCopy {
  template<class T> using CopyGmToL1A = LoadUncachedX<T>;
  using CopyL1ToL0A = ReadCachedX;
  template<class T> using CopyL0CToDst = ToUb;
};

CATLASS_DEVICE void projectUp(GM_ADDR x, GM_ADDR w, uint32_t rows) {
  using Compute = Gemm::Block::BlockMmadTla<Policy, TileShape<kM,kK,kInputK>,
      TileShape<kM,kK,kL0K>, Bf16, Bf16, Bf16, void, UpCopy>;
  if (AscendC::GetBlockIdx() >= kCols) return;
  TileResource res;
  AscendC::GlobalTensor<Bf16> a, b;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(w));
  // A is shared by output columns. B is streamed once for this M tile.
  a.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
  b.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  auto lhs = tla::MakeTensor(a, tla::MakeLayout<Bf16,layout::RowMajor>(rows, modelDim),
                             Arch::PositionGM{});
  auto rhs = tla::MakeTensor(b, tla::MakeLayout<Bf16,layout::zN>(modelDim, 2 * kMid),
                             Arch::PositionGM{});
  auto ta = tla::GetTile(lhs, tla::MakeCoord(0U, 0U), tla::MakeShape(rows, modelDim));
  AscendC::LocalTensor<Bf16> cache(AscendC::TPosition::A1, 0, kM * kInputK);
  AscendC::Nd2NzParams nd{};
  nd.ndNum = 1;
  nd.nValue = rows;
  nd.dValue = kInputK;
  nd.srcDValue = modelDim;
  nd.dstNzC0Stride = kM;
  nd.dstNzNStride = 1;
  AscendC::Mutex::Lock<PIPE_MTE2>(kInputMutex);
  AscendC::DataCopy(cache, a, nd);
  AscendC::Mutex::Unlock<PIPE_MTE2>(kInputMutex);
  Compute block(res, kScratch);
  const uint32_t cores = AscendC::GetBlockNum();
  for (uint32_t col = AscendC::GetBlockIdx(); col < kCols; col += cores) {
    const uint32_t sub = col / cores;
    AscendC::CrossCoreWaitFlag<4, PIPE_FIX>(kUbReady + sub * 16);
    for (uint32_t q = 0; q < 2; ++q) {
      auto tb = tla::GetTile(rhs, tla::MakeCoord(0U, q * kMid + col * kK),
                              tla::MakeShape(modelDim, kK));
      UbTile ub{rows, sub, q};
      block(ta, tb, ub, GemmCoord(rows, kK, modelDim));
    }
  }
  AscendC::PipeBarrier<PIPE_ALL>();
  // AIV0 and AIV1 may now reclaim [0,128 KiB) for FC2.
  for (uint32_t col = AscendC::GetBlockIdx(); col < kCols; col += cores)
    AscendC::CrossCoreSetFlag<4, PIPE_FIX>(kPairReady + (col / cores) * 16);
}

CATLASS_DEVICE void activate(GM_ADDR y, uint32_t rows, uint32_t cores) {
  using namespace AscendC;
  const uint32_t sub = GetSubBlockIdx(), col = GetBlockIdx() / 2 + sub * cores;
  if (col >= kCols) return;
  PipeBarrier<PIPE_ALL>();
  CrossCoreSetFlag<4, PIPE_MTE3>(kUbReady);
  GlobalTensor<Bf16> gm;
  gm.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(y));
  gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
  LocalTensor<Bf16> input(TPosition::VECCALC, 0, 2 * kM * kK);
  LocalTensor<Bf16> output(TPosition::VECOUT, kScratch, 2 * kElems);
  LocalTensor<Bf16> a(TPosition::A1, sub * kPlane, kM * kK);
  CrossCoreWaitFlag<4, PIPE_V>(kPairReady);
  for (uint32_t r = 0; r < rows; r += kRows) {
    const uint32_t count = rows - r < kRows ? rows - r : kRows;
    const uint32_t slot = (r / kRows) & 1;
    const uint8_t id = 24 + slot;
    auto out = output[slot * kElems];
    // The short tile writes exactly the valid rows to both destinations.
    auto gate = input[r * kK];
    auto up = input[(kM + r) * kK];
    Mutex::Lock<PIPE_V>(id);
    swigluRow<kElems>(gate, up, out, count * kK);
    Mutex::Unlock<PIPE_V>(id);
    Mutex::Lock<PIPE_MTE3>(id);
    DataCopy(gm[r * kMid + col * kK], out,
             DataCopyParams{uint16_t(count), kK / 16, 0, (kMid - kK) / 16});
    for (uint32_t t = 0; t < kK / 16; ++t) {
      const uint32_t dst = (t * kM + r) * 16;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
      if ASCEND_IS_AIV {
        copy_ubuf_to_cbuf((__cbuf__ void*)a[dst].GetPhyAddr(),
                          (__ubuf__ void*)out[t * 16].GetPhyAddr(),
                          (uint8_t)0, count, 1, kK / 16 - 1, 0);
      }
#else
      DataCopy(a[dst], out[t * 16], DataCopyParams{uint16_t(count), 1, kK / 16 - 1, 0});
#endif
    }
    Mutex::Unlock<PIPE_MTE3>(id);
    PipeBarrier<PIPE_V>();
  }
}

template<class A, bool Wide>
struct LoadRemoteA {
  typename TileCopy::template CopyGmToL1A<A> copy;
  template<class D, class S>
  CATLASS_DEVICE void operator()(D& d, const S& src) {
    const uint32_t k = tla::get<1>(src.coord()) / kK;
    const uint32_t core = AscendC::GetBlockIdx();
    if constexpr (Wide) {
      if (k / 2 != core / 2) {
        copy(d, src);
        return;
      }
      // One half of the FC2 K256 pair was produced by this AIC's AIV.
      // Only its sibling is fetched, into the correct half of the NZ tile.
      const uint32_t other = (core & 1) ^ 1;
      AscendC::Nd2NzParams nd{};
      nd.ndNum = 1;
      nd.nValue = tla::get<0>(src.originShape());
      nd.dValue = kK;
      nd.srcDValue = kMid;
      nd.dstNzC0Stride = kM;
      nd.dstNzNStride = 1;
      const uint64_t offset = src.layout()(src.coord()) + other * kK;
      AscendC::DataCopy(d.data()[other * kM * kK], src.data()[offset], nd);
    } else if (k != core && k != core + AscendC::GetBlockNum()) {
      copy(d, src);
    }
  }
};
struct ReadLocalA {
  TileCopy::CopyL1ToL0A copy;
  uint32_t step = 0;
  template<class D, class S>
  CATLASS_DEVICE void operator()(D& d, const S& src) {
    // Exactly one M tile, one N tile and two L0 steps per K chunk.
    const uint32_t i = step++;
    const uint32_t k = (i / (kK / kL0K)) % kCols;
    const uint32_t core = AscendC::GetBlockIdx();
    if (k == core || k == core + AscendC::GetBlockNum()) {
      AscendC::LocalTensor<Bf16> a(AscendC::TPosition::A1,
                                    k == core ? 0U : kPlane, kM * kK);
      auto coord = tla::MakeCoord(0U, (i % (kK / kL0K)) * kL0K);
      auto local = tla::MakeTensor(a, src.layout(), coord, Arch::PositionL1{});
      copy(d, local);
    } else {
      copy(d, src);
    }
  }
};
template<bool Wide>
struct DownCopy : TileCopy {
  template<class T> using CopyGmToL1A = LoadRemoteA<T, Wide>;
  using CopyL1ToL0A = ReadLocalA;
};

template<bool Wide>
CATLASS_DEVICE void projectDownTiles(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t rows) {
  constexpr uint32_t width = Wide ? 2 * kK : kK;
  constexpr uint32_t scratch = Wide ? kPlane : kScratch;
  static_assert(scratch + 2 * (kM + kN) * width * sizeof(Bf16) <= 512 * 1024);
  using Compute = Gemm::Block::BlockMmadTla<Policy, TileShape<kM,kN,width>,
      TileShape<kM,kN,kL0K>, Bf16, Bf16, Bf16, void, DownCopy<Wide>>;
  TileResource res;
  AscendC::GlobalTensor<Bf16> a, b, c;
  a.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(x));
  b.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(w));
  // A is shared by output columns. B is streamed once for this M tile.
  a.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
  b.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
  c.SetGlobalBuffer(reinterpret_cast<__gm__ Bf16*>(y));
  auto lhs = tla::MakeTensor(a, tla::MakeLayout<Bf16,layout::RowMajor>(rows, kMid),
                             Arch::PositionGM{});
  auto rhs = tla::MakeTensor(b, tla::MakeLayout<Bf16,layout::zN>(kMid, modelDim),
                             Arch::PositionGM{});
  auto dst = tla::MakeTensor(c, tla::MakeLayout<Bf16,layout::RowMajor>(rows, modelDim),
                             Arch::PositionGM{});
  auto ta = tla::GetTile(lhs, tla::MakeCoord(0U, 0U), tla::MakeShape(rows, kMid));
  Compute block(res, scratch);
  for (uint32_t col = AscendC::GetBlockIdx(); col < kCols; col += AscendC::GetBlockNum()) {
    auto tb = tla::GetTile(rhs, tla::MakeCoord(0U, col * kN), tla::MakeShape(kMid, kN));
    auto tc = tla::GetTile(dst, tla::MakeCoord(0U, col * kN), tla::MakeShape(rows, kN));
    block(ta, tb, tc, GemmCoord(rows, kN, kMid));
  }
  AscendC::PipeBarrier<PIPE_ALL>();
}
CATLASS_DEVICE void projectDown(GM_ADDR x, GM_ADDR w, GM_ADDR y, uint32_t rows) {
  if (AscendC::GetBlockNum() >= kCols)
    projectDownTiles<true>(x, w, y, rows);
  else
    projectDownTiles<false>(x, w, y, rows);
}
}  // namespace ffncv
}  // namespace ec950
}  // namespace

/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#ifndef CATLASS_GEMM_BLOCK_BLOCK_MMAD_STREAM_HPP
#define CATLASS_GEMM_BLOCK_BLOCK_MMAD_STREAM_HPP

#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm/tile/tile_copy.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "catlass/gemm_coord.hpp"

namespace Catlass::Gemm::Block {

// Column width of one accumulator: with TileM of 128 rows, one L0C buffer holds one such tile.
constexpr uint32_t kStreamAccN = 128;

// Cube block over a stream of output tiles of one core, for a projection with one K.
// The L1 tile is TileM x TileN x TileK with TileN up to 256: every tile of A that is loaded from
// GM feeds TileN / 128 accumulators, so a 256-column tile needs a quarter less GM to L1 traffic per
// multiply-add than two 128-column tiles.
// WEIGHT_NZ: B comes in the fractal NZ layout of the weight seen as [columns, K], i.e. by
// 16-column fractals with the fractals of one block of 16 K values one behind the other. The K
// blocks of a tile are then runs of whole fractals in GM, 512 bytes each, which land in L1 in the
// nZ layout of the tile as they are copied. Without it, B is column-major [K, columns] and every
// column of a K stage is a separate 2 * TileK-byte run.
// The K stages form one stream across tiles: the last stages of a tile load the first stages of the
// next one (the caller announces it), so the Cube neither waits for the first loads of a tile nor
// drains L1 between tiles.
// A and B have their own numbers of L1 stages. A stage of B can only be loaded once the K stage
// STAGES_B before it has left L1, so B is at most STAGES_B - 1 stages ahead of the multiply-adds
// however early the load could have started, and a load that takes longer than that stalls the
// Cube. With a wide B tile most of L1 and most of the load time belong to B, which is why B gets
// the stages.
// The accumulators of a tile are copied out one by one after the whole tile is computed; the
// caller may wait for the consumers of the destination between computing and storing a tile.
template <uint32_t STAGES_A_, uint32_t STAGES_B_, bool WEIGHT_NZ_, class L1TileShape_,
          class L0TileShape_, class AType_,
          class BType_, class CType_,
          class TileCopy_ = Gemm::Tile::TileCopy<Arch::AtlasA2, AType_, BType_, CType_, void>,
          class TileMmad_ = Gemm::Tile::TileMmad<Arch::AtlasA2, AType_, BType_, void>>
struct BlockMmadStream {
  using ArchTag = Arch::AtlasA2;
  using L1TileShape = L1TileShape_;
  using L0TileShape = L0TileShape_;
  using ElementA = typename AType_::Element;
  using LayoutA = typename AType_::Layout;
  using ElementB = typename BType_::Element;
  using LayoutB = typename BType_::Layout;
  using ElementC = typename CType_::Element;
  using LayoutC = typename CType_::Layout;
  using TileMmad = TileMmad_;
  using CopyGmToL1A = typename TileCopy_::CopyGmToL1A;
  using CopyGmToL1B = typename TileCopy_::CopyGmToL1B;
  using CopyL1ToL0A = typename TileCopy_::CopyL1ToL0A;
  using CopyL1ToL0B = typename TileCopy_::CopyL1ToL0B;
  using CopyL0CToGm = typename TileCopy_::CopyL0CToGm;
  using ElementAccumulator = typename Gemm::helper::
      ElementAccumulatorSelector<ElementA, ElementB>::ElementAccumulator;
  using LayoutAInL1 = typename CopyL1ToL0A::LayoutSrc;
  using LayoutBInL1 = typename CopyL1ToL0B::LayoutSrc;
  using LayoutAInL0 = typename CopyL1ToL0A::LayoutDst;
  using LayoutBInL0 = typename CopyL1ToL0B::LayoutDst;
  using LayoutCInL0 = layout::zN;
  using L1AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutA>;
  using L1BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutB>;

  static constexpr uint32_t STAGES_A = STAGES_A_;
  static constexpr uint32_t STAGES_B = STAGES_B_;
  static constexpr bool WEIGHT_NZ = WEIGHT_NZ_;
  static constexpr uint32_t TILE_M = L1TileShape::M;
  static constexpr uint32_t TILE_N = L1TileShape::N;
  static constexpr uint32_t TILE_K = L1TileShape::K;
  static constexpr uint32_t STEP_K = L0TileShape::K;
  static constexpr uint32_t L1A_SIZE = TILE_M * TILE_K * sizeof(ElementA);
  static constexpr uint32_t L1B_SIZE = TILE_K * TILE_N * sizeof(ElementB);
  static constexpr uint32_t L0A_SIZE = TILE_M * STEP_K * sizeof(ElementA);
  static constexpr uint32_t L0B_SIZE = STEP_K * TILE_N * sizeof(ElementB);
  static constexpr uint32_t ACC_ELEMENTS = TILE_M * kStreamAccN;
  static constexpr uint32_t ACCS = TILE_N / kStreamAccN;

  static_assert(L1A_SIZE * STAGES_A + L1B_SIZE * STAGES_B <= ArchTag::L1_SIZE,
                "L1 tile exceeding the L1 space!");
  static_assert(L0A_SIZE * 2 <= ArchTag::L0A_SIZE && L0B_SIZE * 2 <= ArchTag::L0B_SIZE,
                "L0 tile exceeding L0A or L0B!");
  static_assert(ACC_ELEMENTS * ACCS * sizeof(ElementAccumulator) <= ArchTag::L0C_SIZE,
                "Accumulators exceeding the L0C space!");
  static_assert(TILE_N % kStreamAccN == 0 && TILE_K % STEP_K == 0,
                "TileN must be a multiple of 128 and TileK a multiple of the L0 step.");
  static_assert(!WEIGHT_NZ || TILE_K % 16 == 0,
                "A fractal NZ weight needs a K stage of a whole number of blocks of 16.");
  // Event ids of the two L1 hand-overs: the first STAGES_A belong to the A stages and the next
  // STAGES_B to the B stages. The first STAGES_A - 1 A stages and STAGES_B - 1 B stages of a tile
  // are the ones loaded ahead into the next tile.
  static_assert(STAGES_A >= 2 && STAGES_B >= 2 && STAGES_A + STAGES_B <= 8,
                "Two to eight stages share the eight event ids.");
  static_assert(std::is_same_v<LayoutC, layout::RowMajor>, "LayoutC only supports RowMajor.");

  // One output tile: its operands at the first row and the first column, and its valid extents.
  // `column` is the index of the first column of B in the weight.
  struct Tile {
    GM_ADDR a;
    GM_ADDR b;
    uint32_t column;
    uint32_t rows;
    uint32_t columns;
  };

  CATLASS_DEVICE BlockMmadStream(Arch::Resource<ArchTag>& resource, LayoutA const& layoutA,
                                 LayoutB const& layoutB, uint32_t k)
      : layoutA_(layoutA), layoutB_(layoutB), k_(k) {
    for (uint32_t i = 0; i < STAGES_A; ++i) {
      l1ATensorList[i] = resource.l1Buf.template GetBufferByByte<ElementA>(L1A_SIZE * i);
      AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(i);
    }
    for (uint32_t i = 0; i < STAGES_B; ++i) {
      l1BTensorList[i] = resource.l1Buf.template GetBufferByByte<ElementB>(
          L1A_SIZE * STAGES_A + L1B_SIZE * i);
      AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(STAGES_A + i);
    }
    for (uint32_t i = 0; i < 2; ++i) {
      l0ATensorList[i] = resource.l0ABuf.template GetBufferByByte<ElementA>(L0A_SIZE * i);
      l0BTensorList[i] = resource.l0BBuf.template GetBufferByByte<ElementB>(L0B_SIZE * i);
      AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(i);
    }
    for (uint32_t i = 0; i < ACCS; ++i) {
      accTensorList[i] = resource.l0CBuf.template GetBufferByByte<ElementAccumulator>(
          ACC_ELEMENTS * i * sizeof(ElementAccumulator));
      AscendC::SetFlag<AscendC::HardEvent::FIX_M>(i);
    }
  }

  CATLASS_DEVICE ~BlockMmadStream() {
    for (uint32_t i = 0; i < STAGES_A + STAGES_B; ++i) {
      AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(i);
    }
    for (uint32_t i = 0; i < 2; ++i) {
      AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(i);
    }
    for (uint32_t i = 0; i < ACCS; ++i) {
      AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(i);
    }
  }

  // Computes the whole tile of k_ and loads the stages ahead of the computation, which are the
  // first stages of `next` towards the end of the tile. `next` is read only when `hasNext`.
  CATLASS_DEVICE void Compute(Tile const& tile, bool hasNext, Tile const& next) {
    const uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(tile.rows);
    const uint32_t nRound = RoundUp<L1BAlignHelper::N_ALIGNED>(tile.columns);
    const uint32_t accs = CeilDiv<kStreamAccN>(nRound);
    const uint32_t kTileCount = CeilDiv<TILE_K>(k_);
    if (loadedA_ == 0) {
      // The first tile of the stream: load every stage but the ones the loop below loads.
      for (uint32_t k = 0; k + 1 < STAGES_A && k < kTileCount; ++k) {
        LoadA(tile, k);
      }
      for (uint32_t k = 0; k + 1 < STAGES_B && k < kTileCount; ++k) {
        LoadB(tile, k);
      }
    }
    for (uint32_t kLoopIdx = 0; kLoopIdx < kTileCount; ++kLoopIdx) {
      // A before B: both buffers are released at the same time and A is needed one stage earlier.
      const uint32_t aheadA = kLoopIdx + STAGES_A - 1;
      if (aheadA < kTileCount) {
        LoadA(tile, aheadA);
      } else if (hasNext) {
        LoadA(next, aheadA - kTileCount);
      }
      const uint32_t aheadB = kLoopIdx + STAGES_B - 1;
      if (aheadB < kTileCount) {
        LoadB(tile, aheadB);
      } else if (hasNext) {
        LoadB(next, aheadB - kTileCount);
      }
      ComputeStage(kLoopIdx, mRound, nRound, accs, kLoopIdx == 0);
    }
  }

  // Copies the accumulators of the tile computed last into gmC, whose rows are layoutC.stride()
  // elements apart: accumulator by accumulator, so that the copy of one starts as soon as the
  // multiply-adds into it are complete.
  CATLASS_DEVICE void Store(Tile const& tile, AscendC::GlobalTensor<ElementC> const& gmC,
                            LayoutC const& layoutC) {
    const uint32_t mRound = RoundUp<L1AAlignHelper::M_ALIGNED>(tile.rows);
    const uint32_t nRound = RoundUp<L1BAlignHelper::N_ALIGNED>(tile.columns);
    const uint32_t accs = CeilDiv<kStreamAccN>(nRound);
    // One FIX_M flag per accumulator (one event id each), so an accumulator that a tile leaves
    // unused is declared free as well: every tile waits for all of them before its first
    // multiply-adds.
    for (uint32_t acc = 0; acc < ACCS; ++acc) {
      if (acc < accs) {
        const uint32_t n = acc == accs - 1 ? nRound - acc * kStreamAccN : kStreamAccN;
        const uint32_t nValid =
            tile.columns - acc * kStreamAccN < n ? tile.columns - acc * kStreamAccN : n;
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(acc);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(acc);
        auto layoutInL0C = LayoutCInL0::MakeLayoutInL0C(MakeCoord(mRound, n));
        LayoutC layoutBlock = layoutC.GetTileLayout(MakeCoord(tile.rows, nValid));
        copyL0CToGm(gmC[layoutC.GetOffset(MatrixCoord{0, acc * kStreamAccN})], accTensorList[acc],
                    layoutBlock, layoutInL0C);
      }
      AscendC::SetFlag<AscendC::HardEvent::FIX_M>(acc);
    }
  }

 private:
  // Loads A of K stage `kLoopIdx` of `tile` into the next free L1 stage of A.
  CATLASS_DEVICE void LoadA(Tile const& tile, uint32_t kLoopIdx) {
    const uint32_t buffer = loadedA_ % STAGES_A;
    const uint32_t kActual = k_ - kLoopIdx * TILE_K < TILE_K ? k_ - kLoopIdx * TILE_K : TILE_K;
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(buffer);
    AscendC::GlobalTensor<ElementA> gmA;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA*>(tile.a));
    auto layoutTileA = layoutA_.GetTileLayout(MakeCoord(tile.rows, kActual));
    copyGmToL1A(l1ATensorList[buffer],
                gmA[layoutA_.GetOffset(MatrixCoord{0, kLoopIdx * TILE_K})],
                layoutAInL1_, layoutTileA);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(buffer);
    ++loadedA_;
  }

  // Loads B of K stage `kLoopIdx` of `tile` into the next free L1 stage of B.
  CATLASS_DEVICE void LoadB(Tile const& tile, uint32_t kLoopIdx) {
    const uint32_t buffer = STAGES_A + loadedB_ % STAGES_B;
    const uint32_t kActual = k_ - kLoopIdx * TILE_K < TILE_K ? k_ - kLoopIdx * TILE_K : TILE_K;
    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(buffer);
    if constexpr (WEIGHT_NZ) {
      LoadWeightNz(l1BTensorList[loadedB_ % STAGES_B], tile, kLoopIdx, kActual);
    } else {
      AscendC::GlobalTensor<ElementB> gmB;
      gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(tile.b));
      auto layoutTileB = layoutB_.GetTileLayout(MakeCoord(kActual, tile.columns));
      copyGmToL1B(l1BTensorList[loadedB_ % STAGES_B],
                  gmB[layoutB_.GetOffset(MatrixCoord{kLoopIdx * TILE_K, 0})],
                  layoutBInL1_, layoutTileB);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(buffer);
    ++loadedB_;
  }

  // K stage `kLoopIdx` of the tile's columns of a fractal NZ weight (see WEIGHT_NZ): one copy of
  // kActual / 16 blocks, each the tile's 16-column fractals of one block of 16 K values.
  CATLASS_DEVICE void LoadWeightNz(AscendC::LocalTensor<ElementB> const& l1B, Tile const& tile,
                                   uint32_t kLoopIdx, uint32_t kActual) {
    // `tile.b` points at the tile's first column of the column-major weight; the fractal NZ
    // weight is addressed from its start.
    GM_ADDR weight =
        tile.b - static_cast<uint64_t>(tile.column) * layoutB_.shape(0) * sizeof(ElementB);
    AscendC::GlobalTensor<ElementB> gmWeight;
    gmWeight.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB*>(weight));
    const uint32_t fractals = (layoutB_.shape(1) + 15) / 16;  // 16-column fractals of the weight
    const uint32_t count = (tile.columns + 15) / 16;          // ... of this tile
    const uint64_t first =
        (static_cast<uint64_t>(kLoopIdx) * (TILE_K / 16) * fractals + tile.column / 16) * 256;
    // The fractals of the K blocks follow each other in L1 at the pitch of a full tile row.
    const AscendC::DataCopyParams copy{
        static_cast<uint16_t>(kActual / 16), static_cast<uint16_t>(count * 16),
        static_cast<uint16_t>((fractals - count) * 16),
        static_cast<uint16_t>((TILE_N / 16 - count) * 16)};
    AscendC::DataCopy(l1B, gmWeight[first], copy);
  }

  // Multiplies the K stage `kLoopIdx`, A of which is in L1 stage `computed_` of A and B in L1
  // stage `computed_` of B, into the accumulators. `initC`: the first stage of the tile, which resets the accumulators.
  CATLASS_DEVICE void ComputeStage(uint32_t kLoopIdx, uint32_t mRound, uint32_t nRound,
                                   uint32_t accs, bool initC) {
    const uint32_t bufferA = computed_ % STAGES_A;
    const uint32_t bufferB = computed_ % STAGES_B;
    const uint32_t kActual = k_ - kLoopIdx * TILE_K < TILE_K ? k_ - kLoopIdx * TILE_K : TILE_K;
    const uint32_t kPartLoop = CeilDiv<STEP_K>(kActual);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(bufferA);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(STAGES_A + bufferB);
    for (uint32_t kPartIdx = 0; kPartIdx < kPartLoop; ++kPartIdx) {
      const uint32_t kPartActual =
          kPartIdx == kPartLoop - 1 ? kActual - kPartIdx * STEP_K : STEP_K;
      const uint32_t slot = l0ListId_;
      AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
      auto layoutAInL0 = LayoutAInL0::template MakeLayout<ElementA>(mRound, kPartActual);
      auto l1ATile = l1ATensorList[bufferA][layoutAInL1_.GetOffset(
          MatrixCoord{0, kPartIdx * STEP_K})];
      copyL1ToL0A(l0ATensorList[slot], l1ATile, layoutAInL0, layoutAInL1_);
      for (uint32_t acc = 0; acc < accs; ++acc) {
        const uint32_t n = acc == accs - 1 ? nRound - acc * kStreamAccN : kStreamAccN;
        auto layoutBInL0 = LayoutBInL0::template MakeLayout<ElementB>(kPartActual, n);
        auto l1BTile = l1BTensorList[bufferB][layoutBInL1_.GetOffset(
            MatrixCoord{kPartIdx * STEP_K, acc * kStreamAccN})];
        copyL1ToL0B(l0BTensorList[slot][acc * STEP_K * kStreamAccN], l1BTile, layoutBInL0,
                    layoutBInL1_);
        // The accumulator `acc` has its operands of this step once A and the first acc + 1
        // B tiles have landed: the copy pipe carries them out in this order.
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(acc);
      }
      if (kPartIdx == kPartLoop - 1) {
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(bufferA);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(STAGES_A + bufferB);
      }
      for (uint32_t acc = 0; acc < ACCS; ++acc) {
        if (initC && kPartIdx == 0) {
          // The accumulator still holds the previous tile until its copy is complete.
          AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(acc);
        }
        if (acc >= accs) {
          continue;
        }
        const uint32_t n = acc == accs - 1 ? nRound - acc * kStreamAccN : kStreamAccN;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(acc);
        tileMmad(accTensorList[acc], l0ATensorList[slot],
                 l0BTensorList[slot][acc * STEP_K * kStreamAccN], mRound, n, kPartActual,
                 initC && kPartIdx == 0);
      }
      // Both L0 tiles are free again once the multiply-adds that read them have run.
      AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
      l0ListId_ = l0ListId_ == 0 ? 1 : 0;
    }
    ++computed_;
  }

  LayoutA layoutA_;
  LayoutB layoutB_;
  uint32_t k_;
  LayoutAInL1 layoutAInL1_ = LayoutAInL1::template MakeLayout<ElementA>(TILE_M, TILE_K);
  LayoutBInL1 layoutBInL1_ = LayoutBInL1::template MakeLayout<ElementB>(TILE_K, TILE_N);
  AscendC::LocalTensor<ElementA> l1ATensorList[STAGES_A];
  AscendC::LocalTensor<ElementB> l1BTensorList[STAGES_B];
  AscendC::LocalTensor<ElementA> l0ATensorList[2];
  AscendC::LocalTensor<ElementB> l0BTensorList[2];
  AscendC::LocalTensor<ElementAccumulator> accTensorList[ACCS];
  uint32_t loadedA_ = 0;
  uint32_t loadedB_ = 0;
  uint32_t computed_ = 0;
  uint32_t l0ListId_ = 0;
  TileMmad tileMmad;
  CopyGmToL1A copyGmToL1A;
  CopyGmToL1B copyGmToL1B;
  CopyL1ToL0A copyL1ToL0A;
  CopyL1ToL0B copyL1ToL0B;
  CopyL0CToGm copyL0CToGm;
};

}  // namespace Catlass::Gemm::Block

#endif  // CATLASS_GEMM_BLOCK_BLOCK_MMAD_STREAM_HPP

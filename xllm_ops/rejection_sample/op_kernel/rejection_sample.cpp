/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include "kernel_operator.h"

namespace {
using namespace AscendC;
// Preserve the 8192-element CDF bins and FP32 reduction order. Coalesce two
// logical tiles per DMA for normalization without changing bin boundaries.
constexpr uint32_t kTile = 8192;
constexpr uint32_t kPrefetchTiles = 2;
constexpr uint32_t kBlock = 8;   // FP32 lanes in a 32-byte UB block
constexpr uint32_t kGroup = 64;  // one FP32 vector repeat
// The broadcast Sub and WholeReduceSum issue at most 255 vector repeats.
static_assert(kTile % kGroup == 0 && kTile / kGroup <= 255);
constexpr float kNegInf = -__builtin_inff();

// The input queue owns the MTE2/Vector dependencies. Scalar UB accesses and
// writes of the compact output row still require explicit pipeline handoffs.
template <HardEvent Event>
__aicore__ inline void fence() {
  const event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(Event));
  SetFlag<Event>(id);
  WaitFlag<Event>(id);
}

struct Distribution {
  float max = kNegInf;
  float sum = 0.0f;          // sum(exp(logits - max))
  float proposal = kNegInf;  // unnormalized logit of the proposed token
  uint32_t argmax = 0;
};

template <typename T>
class RejectionSampler final {
 public:
  __aicore__ inline void run(GM_ADDR target,
                             GM_ADDR ids,
                             GM_ADDR draft,
                             GM_ADDR uniforms,
                             GM_ADDR mask,
                             GM_ADDR out,
                             const RejectionSampleTilingData& tiling) {
    vocab_ = tiling.vocab;
    width_ = tiling.width;
    tiles_ = (vocab_ + kTile - 1) / kTile;
    target_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(target));
    ids_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ids));
    out_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(out));
    if (draft != nullptr) {
      draft_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(draft));
    }
    if (uniforms != nullptr) {
      uniforms_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(uniforms));
    }
    if (mask != nullptr) {
      mask_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask));
    }
    const uint32_t capacity = ((tile_size(0) + kGroup - 1) / kGroup) * kGroup;
    const uint32_t window =
        ((tile_size(0, kPrefetchTiles) + kGroup - 1) / kGroup) * kGroup;
    pipe_.InitBuffer(inputs_, /*num=*/2, window * sizeof(T));
    // FP32 operates in the VECIN buffers. Narrow inputs use a separate
    // FP32 tile; the draft cast and the subsequent reduction share scratch.
    if constexpr (!IsSameType<T, float>::value) {
      pipe_.InitBuffer(cast_buf_, capacity * sizeof(float));
    }
    pipe_.InitBuffer(work_buf_, capacity * sizeof(float));
    const uint32_t hist_stride = (tiles_ + kBlock - 1) / kBlock * kBlock;
    // The vector reductions write to aligned slots without a V->S fence per
    // tile. Gather their first lanes into dense histograms after the scan.
    pipe_.InitBuffer(meta_buf_,
                     (2 * tiles_ * kBlock + 3 * hist_stride + kTile / kGroup +
                      kGroup + 2 * kBlock) *
                         sizeof(float));
    max_slots_ = meta_buf_.Get<float>();
    mass_slots_ = max_slots_[tiles_ * kBlock];
    maxima_ = mass_slots_[tiles_ * kBlock];
    masses_ = maxima_[hist_stride];
    offsets_ = masses_[hist_stride].ReinterpretCast<uint32_t>();
    groups_ = masses_[2 * hist_stride];
    scalar_ = groups_[kTile / kGroup];
    broadcast_ = scalar_[2 * kBlock];
    // Brcb reads eight source lanes, although the repeated Sub uses only lane
    // 0.
    Duplicate(scalar_[kBlock], 0.0f, kBlock);
    for (uint32_t i = 0; i < tiles_; ++i) {
      offsets_.SetValue(i, static_cast<uint32_t>(i * kBlock * sizeof(float)));
    }
    fence<HardEvent::S_V>();
    pipe_.InitBuffer(output_buf_, ((width_ + 3) / 4) * 32);
    for (uint32_t row = GetBlockIdx(); row < tiling.batch;
         row += GetBlockNum()) {
      const bool random =
          uniforms != nullptr && (mask == nullptr || mask_.GetValue(row) != 0);
      verify(row, random, draft != nullptr);
    }
  }

 private:
  __aicore__ inline uint32_t tile_size(uint32_t tile,
                                       uint32_t tiles = 1) const {
    const uint32_t remaining = vocab_ - tile * kTile;
    return remaining < tiles * kTile ? remaining : tiles * kTile;
  }

  __aicore__ inline LocalTensor<float> as_float(
      LocalTensor<T> raw,
      TBuf<TPosition::VECCALC>& scratch,
      uint32_t count) {
    if constexpr (IsSameType<T, float>::value) {
      return raw.template ReinterpretCast<float>();
    } else {
      auto values = scratch.Get<float>();
      Cast(values, raw, RoundMode::CAST_NONE, count);
      return values;
    }
  }

  __aicore__ inline float sum(LocalTensor<float> values, uint32_t count) {
    fence<HardEvent::S_V>();
    ReduceSum(scalar_, values, work_buf_.Get<float>(), count);
    fence<HardEvent::V_S>();
    return scalar_.GetValue(0);
  }

  __aicore__ inline void exp_shift(LocalTensor<float> values,
                                   float maximum,
                                   uint32_t count) {
    Adds(values, values, -maximum, count);
    Exp(values, values, count);
  }

  __aicore__ inline void prefetch(GlobalTensor<T> row,
                                  uint32_t tile,
                                  uint32_t tiles = 1) {
    auto raw = inputs_.AllocTensor<T>();
    const DataCopyExtParams copy{
        1, static_cast<uint32_t>(tile_size(tile, tiles) * sizeof(T)), 0, 0, 0};
    DataCopyPad(
        raw, row[tile * kTile], copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    inputs_.EnQue(raw);
  }

  // Broadcast lane 0 of the tile maximum within one block, then reuse that
  // block for all vector repeats. An entirely masked tile contributes zero:
  // subtract a finite floor rather than computing -inf - (-inf).
  __aicore__ inline void tile_exp(LocalTensor<float> values,
                                  LocalTensor<float> maximum,
                                  uint32_t n) {
    auto finite = scalar_[kBlock];
    Maxs(finite, maximum, -__FLT_MAX__, 1);
    Brcb(broadcast_, finite, 1, {1, 8});
    const BinaryRepeatParams strides{1, 1, 0, 8, 8, 0};
    const uint32_t full = n / kGroup;
    if (full > 0) {
      Sub(values,
          values,
          broadcast_,
          kGroup,
          static_cast<uint8_t>(full),
          strides);
    }
    if (n % kGroup != 0) {
      auto tail = values[full * kGroup];
      Sub(tail, tail, broadcast_, n % kGroup, 1, strides);
    }
    Exp(values, values, n);
  }

  __aicore__ inline void summarize_tile(LocalTensor<T> raw,
                                        uint32_t tile,
                                        int64_t id,
                                        bool random,
                                        Distribution& stats) {
    const uint32_t n = tile_size(tile);
    auto values = as_float(raw, cast_buf_, n);
    auto maximum = max_slots_[tile * kBlock];
    ReduceMax(maximum, values, work_buf_.Get<float>(), n, !random);
    if (random) {
      if (id >= tile * kTile && id < tile * kTile + n) {
        fence<HardEvent::V_S>();
        stats.proposal =
            values.GetValue(static_cast<uint32_t>(id) - tile * kTile);
        fence<HardEvent::S_V>();
      }
      tile_exp(values, maximum, n);
      ReduceSum(mass_slots_[tile * kBlock], values, work_buf_.Get<float>(), n);
    }
  }

  __aicore__ inline Distribution summarize(GlobalTensor<T> row,
                                           int64_t id,
                                           bool random) {
    Distribution stats;
    prefetch(row, /*tile=*/0, kPrefetchTiles);
    for (uint32_t tile = 0; tile < tiles_; tile += kPrefetchTiles) {
      auto raw = inputs_.DeQue<T>();
      if (tile + kPrefetchTiles < tiles_) {
        prefetch(row, tile + kPrefetchTiles, kPrefetchTiles);
      }
      summarize_tile(raw, tile, id, random, stats);
      if (tile + 1 < tiles_) {
        summarize_tile(raw[kTile], tile + 1, id, random, stats);
      }
      inputs_.FreeTensor(raw);
    }
    Gather(maxima_, max_slots_, offsets_, 0, tiles_);
    ReduceMax(scalar_, maxima_, work_buf_.Get<float>(), tiles_, !random);
    fence<HardEvent::V_S>();
    stats.max = scalar_.GetValue(0);
    if (!random) {
      const uint32_t best_tile =
          scalar_.ReinterpretCast<uint32_t>().GetValue(1);
      stats.argmax =
          best_tile * kTile + max_slots_.ReinterpretCast<uint32_t>().GetValue(
                                  best_tile * kBlock + 1);
    } else if (stats.max != kNegInf) {
      Gather(masses_, mass_slots_, offsets_, 0, tiles_);
      exp_shift(maxima_, stats.max, tiles_);
      Mul(masses_, masses_, maxima_, tiles_);
      stats.sum = sum(masses_, tiles_);
    }
    return stats;
  }

  __aicore__ inline bool accept(const Distribution& p,
                                const Distribution& q,
                                float u) {
    if (p.proposal == kNegInf) {
      return false;
    }
    if (q.proposal == kNegInf) {
      return true;
    }
    scalar_.SetValue(0, p.sum);
    scalar_.SetValue(1, q.sum);
    scalar_.SetValue(2, u);
    fence<HardEvent::S_V>();
    Ln(scalar_, scalar_, 3);
    fence<HardEvent::V_S>();
    const float log_ratio = ((p.proposal - p.max) - (q.proposal - q.max)) +
                            (scalar_.GetValue(1) - scalar_.GetValue(0));
    return log_ratio >= 0.0f || scalar_.GetValue(2) < log_ratio;
  }

  // Return the bin and leave the threshold relative to that bin. Never
  // select a zero-mass token even if the FP32 reduction rounded the sum up.
  __aicore__ inline uint32_t choose(LocalTensor<float> bins,
                                    uint32_t n,
                                    float& threshold) {
    uint32_t last = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const float mass = bins.GetValue(i);
      if (mass > 0.0f) {
        last = i;
        if (threshold < mass) {
          return i;
        }
        threshold -= mass;
      }
    }
    threshold = bins.GetValue(last);
    return last;
  }

  __aicore__ inline uint32_t select_lane(LocalTensor<float> weights,
                                         uint32_t n,
                                         float threshold) {
    const uint32_t full_groups = n / kGroup;
    if (full_groups > 0) {
      WholeReduceSum(groups_, weights, kGroup, full_groups, 1, 1, 8);
    }
    if (n % kGroup != 0) {
      groups_.SetValue(full_groups,
                       sum(weights[full_groups * kGroup], n % kGroup));
    }
    fence<HardEvent::V_S>();
    const uint32_t offset =
        choose(groups_, (n + kGroup - 1) / kGroup, threshold) * kGroup;
    const uint32_t count = n - offset < kGroup ? n - offset : kGroup;
    return offset + choose(weights[offset], count, threshold);
  }

  // Either accumulate this tile's mass, or select a token in the winning tile.
  // Stage p and q together; FP32 weights need no additional UB copy. The
  // vector reduction can reuse q's cast scratch after the subtraction.
  template <bool Select>
  __aicore__ inline uint32_t weight_tile(GlobalTensor<T> target,
                                         GlobalTensor<T> draft,
                                         uint32_t tile,
                                         const Distribution& p,
                                         const Distribution& q,
                                         bool residual,
                                         float threshold = 0.0f) {
    const uint32_t n = tile_size(tile);
    prefetch(target, tile);
    if (residual) {
      prefetch(draft, tile);
    }
    auto raw_p = inputs_.DeQue<T>();
    auto weights = as_float(raw_p, cast_buf_, n);
    exp_shift(weights, p.max, n);
    LocalTensor<T> raw_q;
    if (residual) {
      raw_q = inputs_.DeQue<T>();
      auto y = as_float(raw_q, work_buf_, n);
      exp_shift(y, q.max, n);
      Muls(y, y, p.sum / q.sum, n);
      Sub(weights, weights, y, n);
      Maxs(weights, weights, 0.0f, n);
    }
    uint32_t token = 0;
    if constexpr (Select) {
      token = tile * kTile + select_lane(weights, n, threshold);
      fence<HardEvent::S_V>();
    } else {
      ReduceSum(mass_slots_[tile * kBlock], weights, work_buf_.Get<float>(), n);
    }
    inputs_.FreeTensor(raw_p);
    if (residual) {
      inputs_.FreeTensor(raw_q);
    }
    return token;
  }

  __aicore__ inline uint32_t sample(GlobalTensor<T> target,
                                    GlobalTensor<T> draft,
                                    const Distribution& p,
                                    const Distribution& q,
                                    bool residual,
                                    float u) {
    float total = p.sum;
    if (residual) {
      for (uint32_t tile = 0; tile < tiles_; ++tile) {
        weight_tile<false>(target, draft, tile, p, q, true);
      }
      Gather(masses_, mass_slots_, offsets_, 0, tiles_);
      total = sum(masses_, tiles_);
      if (!(total > 0.0f) && p.sum > 0.0f) {
        // A residual below FP32 resolution can disappear after subtraction.
        // Never return a masked token just because its index is zero.
        residual = false;
        total = summarize(target, /*id=*/-1, /*random=*/true).sum;
      }
    }
    if (!(total > 0.0f)) {
      return 0;
    }
    float threshold = u * total;
    const uint32_t tile = choose(masses_, tiles_, threshold);
    return weight_tile<true>(target, draft, tile, p, q, residual, threshold);
  }

  __aicore__ inline void verify(uint32_t row, bool random, bool has_draft) {
    const int64_t base = static_cast<int64_t>(row) * width_;
    const int64_t draft_base = static_cast<int64_t>(row) * (width_ - 1);
    auto output = output_buf_.Get<int64_t>();
    uint32_t step = 0;
    for (; step < width_; ++step) {
      const bool bonus = step == width_ - 1;
      const int64_t id = bonus ? -1 : ids_.GetValue(draft_base + step);
      const bool valid = id >= 0 && id < vocab_;
      auto target = target_[(base + step) * vocab_];
      const Distribution p =
          summarize(target, has_draft && valid ? id : -1, random);
      uint32_t token;
      if (!random) {
        token = p.argmax;
      } else if (has_draft && valid) {
        auto draft = draft_[(draft_base + step) * vocab_];
        const Distribution q = summarize(draft, id, true);
        if (accept(p, q, uniforms_.GetValue(base + step))) {
          output.SetValue(step, id);
          continue;
        }
        token = sample(
            target, draft, p, q, true, uniforms_.GetValue(base + width_ - 1));
        output.SetValue(step, token);
        ++step;
        break;  // A residual draw need not differ from the proposed id.
      } else {
        // For a point-mass proposal, drawing x~p and accepting iff x==id
        // gives both the correct acceptance and conditional recovery laws.
        token = sample(
            target, target, p, p, false, uniforms_.GetValue(base + step));
      }
      output.SetValue(step, token);
      if (!valid || token != id) {
        ++step;
        break;
      }
    }
    for (; step < width_; ++step) {
      output.SetValue(step, -1);
    }
    // An exact-byte DMA (not scalar GM stores) permits adjacent unaligned
    // output rows to be owned by different AIVs without cache-line races.
    fence<HardEvent::S_MTE3>();
    DataCopyPad(
        out_[base],
        output,
        DataCopyExtParams{
            1, static_cast<uint32_t>(width_ * sizeof(int64_t)), 0, 0, 0});
    fence<HardEvent::MTE3_S>();
  }

  TPipe pipe_;
  TQue<TPosition::VECIN, 2> inputs_;
  TBuf<TPosition::VECCALC> cast_buf_, work_buf_, meta_buf_, output_buf_;
  GlobalTensor<T> target_, draft_;
  GlobalTensor<int64_t> ids_, out_;
  GlobalTensor<uint8_t> mask_;
  GlobalTensor<float> uniforms_;
  LocalTensor<float> masses_, maxima_, max_slots_, mass_slots_, groups_,
      scalar_, broadcast_;
  LocalTensor<uint32_t> offsets_;
  uint32_t vocab_, width_, tiles_;
};
}  // namespace

extern "C" __global__ __aicore__ void rejection_sample(GM_ADDR target_logits,
                                                       GM_ADDR draft_ids,
                                                       GM_ADDR draft_logits,
                                                       GM_ADDR uniforms,
                                                       GM_ADDR do_sample,
                                                       GM_ADDR tokens,
                                                       GM_ADDR workspace,
                                                       GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  RejectionSampler<DTYPE_TARGET_LOGITS> sampler;
  sampler.run(target_logits,
              draft_ids,
              draft_logits,
              uniforms,
              do_sample,
              tokens,
              data);
}

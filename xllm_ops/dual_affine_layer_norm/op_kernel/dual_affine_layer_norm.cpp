/* Copyright 2026 The xLLM Authors.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "dual_affine_layer_norm_tiling.h"
#include "kernel_operator.h"

namespace {
using namespace AscendC;

template <typename T>
class DualAffineLayerNormKernel final {
 public:
  __aicore__ inline void init(GM_ADDR x,
                              GM_ADDR gamma1,
                              GM_ADDR beta1,
                              GM_ADDR gamma2,
                              GM_ADDR beta2,
                              GM_ADDR y1,
                              GM_ADDR y2,
                              const DualAffineLayerNormTilingData& data) {
    data_ = data;
    x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    y1_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y1));
    y2_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y2));
    params_[0].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gamma1));
    params_[1].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta1));
    params_[2].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gamma2));
    params_[3].SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta2));
    pipe_.InitBuffer(
        params_queue_, 1, uint64_t{4} * data_.aligned_cols * sizeof(T));
    pipe_.InitBuffer(input_queue_, 1, uint64_t{data_.aligned_cols} * sizeof(T));
    pipe_.InitBuffer(
        output_queue_, 1, uint64_t{data_.aligned_cols} * sizeof(T));
    pipe_.InitBuffer(z_buffer_, uint64_t{data_.aligned_cols} * sizeof(float));
    pipe_.InitBuffer(work_buffer_,
                     uint64_t{data_.aligned_cols} * sizeof(float));
    pipe_.InitBuffer(affine_buffer_,
                     uint64_t{data_.aligned_cols} * sizeof(float));
  }

  __aicore__ inline void process() {
    LocalTensor<T> parameters = params_queue_.template AllocTensor<T>();
    for (uint32_t i = 0; i < 4; ++i) {
      copy_in(
          parameters[uint64_t{i} * data_.aligned_cols], params_[i], data_.cols);
    }
    params_queue_.EnQue(parameters);
    parameters = params_queue_.template DeQue<T>();
    for (uint64_t row = GetBlockIdx(); row < data_.rows; row += data_.cores) {
      const uint64_t offset = row * data_.cols;
      normalize(offset);
      affine(parameters, 0, y1_[offset]);
      affine(parameters, 2, y2_[offset]);
    }
    params_queue_.FreeTensor(parameters);
  }

 private:
  __aicore__ inline void copy_in(LocalTensor<T> dst,
                                 GlobalTensor<T> src,
                                 uint32_t count) {
    const DataCopyExtParams copy{
        1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    const DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    DataCopyPad(dst, src, copy, pad);
  }

  __aicore__ inline float scalar(LocalTensor<float> value) {
    const event_t event =
        static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(event);
    WaitFlag<HardEvent::V_S>(event);
    return value.GetValue(0);
  }

  __aicore__ inline void normalize(uint64_t offset) {
    LocalTensor<T> raw = input_queue_.template AllocTensor<T>();
    copy_in(raw, x_[offset], data_.cols);
    input_queue_.EnQue(raw);
    raw = input_queue_.template DeQue<T>();
    LocalTensor<float> z = z_buffer_.Get<float>();
    LocalTensor<float> work = work_buffer_.Get<float>();
    LocalTensor<float> stats = affine_buffer_.Get<float>();
    Cast(z, raw, RoundMode::CAST_NONE, data_.cols);
    const float origin = scalar(z);
    // Shift before summation to preserve constant rows and small variance.
    Adds(z, z, -origin, data_.cols);
    ReduceSum(stats, z, work, data_.cols);
    const float mean =
        scalar(stats) / static_cast<float>(static_cast<int32_t>(data_.cols));
    Adds(z, z, -mean, data_.cols);
    Mul(work, z, z, data_.cols);
    ReduceSum(stats, work, stats[8], data_.cols);
    Muls(stats,
         stats,
         1.0f / static_cast<float>(static_cast<int32_t>(data_.cols)),
         1);
    Adds(stats, stats, data_.epsilon, 1);
    Sqrt(stats, stats, 1);
    const float inverse_std = 1.0f / scalar(stats);
    Muls(z, z, inverse_std, data_.cols);
    input_queue_.FreeTensor(raw);
  }

  __aicore__ inline void affine(LocalTensor<T> parameters,
                                uint32_t branch,
                                GlobalTensor<T> output) {
    LocalTensor<float> z = z_buffer_.Get<float>();
    LocalTensor<float> work = work_buffer_.Get<float>();
    LocalTensor<float> parameter = affine_buffer_.Get<float>();
    Cast(parameter,
         parameters[uint64_t{branch} * data_.aligned_cols],
         RoundMode::CAST_NONE,
         data_.cols);
    Mul(work, z, parameter, data_.cols);
    Cast(parameter,
         parameters[uint64_t{branch + 1} * data_.aligned_cols],
         RoundMode::CAST_NONE,
         data_.cols);
    Add(work, work, parameter, data_.cols);
    LocalTensor<T> result = output_queue_.template AllocTensor<T>();
    Cast(result, work, RoundMode::CAST_RINT, data_.cols);
    output_queue_.EnQue(result);
    result = output_queue_.template DeQue<T>();
    const DataCopyExtParams copy{
        1, static_cast<uint32_t>(data_.cols * sizeof(T)), 0, 0, 0};
    DataCopyPad(output, result, copy);
    output_queue_.FreeTensor(result);
  }

  TPipe pipe_;
  TQue<TPosition::VECIN, 1> params_queue_;
  TQue<TPosition::VECIN, 1> input_queue_;
  TQue<TPosition::VECOUT, 1> output_queue_;
  TBuf<TPosition::VECCALC> z_buffer_, work_buffer_, affine_buffer_;
  GlobalTensor<T> x_, y1_, y2_, params_[4];
  DualAffineLayerNormTilingData data_;
};
}  // namespace

#ifndef DUAL_AFFINE_LAYER_NORM_DIRECT
extern "C" __global__ __aicore__ void dual_affine_layer_norm(GM_ADDR x,
                                                             GM_ADDR gamma1,
                                                             GM_ADDR beta1,
                                                             GM_ADDR gamma2,
                                                             GM_ADDR beta2,
                                                             GM_ADDR y1,
                                                             GM_ADDR y2,
                                                             GM_ADDR workspace,
                                                             GM_ADDR tiling) {
  REGISTER_TILING_DEFAULT(DualAffineLayerNormTilingData);
  GET_TILING_DATA(data, tiling);
  DualAffineLayerNormKernel<DTYPE_X> kernel;
  kernel.init(x, gamma1, beta1, gamma2, beta2, y1, y2, data);
  kernel.process();
}

#endif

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

#define DUAL_AFFINE_LAYER_NORM_DIRECT
#include "dual_affine_layer_norm.cpp"

extern "C" __global__ __aicore__ void dual_affine_layer_norm_fp16(
    GM_ADDR x,
    GM_ADDR gamma1,
    GM_ADDR beta1,
    GM_ADDR gamma2,
    GM_ADDR beta2,
    GM_ADDR y1,
    GM_ADDR y2,
    uint32_t rows,
    uint32_t cols,
    uint32_t cores,
    float epsilon) {
  const DualAffineLayerNormTilingData data{
      rows, cols, ((cols + 15) / 16) * 16, cores, epsilon};
  DualAffineLayerNormKernel<half> kernel;
  kernel.init(x, gamma1, beta1, gamma2, beta2, y1, y2, data);
  kernel.process();
}
extern "C" __global__ __aicore__ void dual_affine_layer_norm_bf16(
    GM_ADDR x,
    GM_ADDR gamma1,
    GM_ADDR beta1,
    GM_ADDR gamma2,
    GM_ADDR beta2,
    GM_ADDR y1,
    GM_ADDR y2,
    uint32_t rows,
    uint32_t cols,
    uint32_t cores,
    float epsilon) {
  const DualAffineLayerNormTilingData data{
      rows, cols, ((cols + 15) / 16) * 16, cores, epsilon};
  DualAffineLayerNormKernel<bfloat16_t> kernel;
  kernel.init(x, gamma1, beta1, gamma2, beta2, y1, y2, data);
  kernel.process();
}

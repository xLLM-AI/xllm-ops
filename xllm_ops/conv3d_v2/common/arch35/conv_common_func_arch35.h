/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_common_func_arch35.h
 * \brief
 */

#ifndef CONV_COMMON_FUNC_ARCH35_H
#define CONV_COMMON_FUNC_ARCH35_H

#include <cstring>
#include "conv_config.h"
#include "conv_framework_util_arch35.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 5162)
#include "conv_iterate_impl.h"
#else
#include "../arch51/conv_iterate_impl_arch51.h"
#endif
#include "conv_opt_group_impl.h"
#include "conv_util.h"

namespace ConvFunc {
using namespace conv;

CONV_DECLARE_REG_IMPL(SetFmap);
CONV_DECLARE_REG_IMPL(SetWeight);
CONV_DECLARE_REG_IMPL(SetWeight5HD);
CONV_DECLARE_REG_IMPL(SetBias);
CONV_DECLARE_REG_IMPL(SetScale);
CONV_DECLARE_REG_IMPL(SetFixpipeParams);
CONV_DECLARE_REG_IMPL(ConvPreProcess);
CONV_DECLARE_REG_IMPL(ConvPostProcess);
CONV_DECLARE_REG_IMPL(IterateAll);
CONV_DECLARE_REG_IMPL(GetTensorC);
CONV_DECLARE_REG_IMPL(End);

using TypeFalse = struct {
    __uint128_t _[1024];
};

template <class Intf, uint32_t ImplType>
struct SetFmap {
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::FmapT>& fmap)
    {
        self->ctx.agm.SetGlobalBuffer(fmap.GetPhyAddr(0), fmap.GetSize());
        self->ctx.isFirstIterate = true;
    }
};

template <class Intf, uint32_t ImplType>
struct SetWeight {
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::WeightT>& weight)
    {
        self->ctx.bgm.SetGlobalBuffer(weight.GetPhyAddr(0), weight.GetSize());
        self->ctx.isFirstIterate = true;
    }
};

template <class Intf, uint32_t ImplType>
struct SetWeight5HD {
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::WeightT>& weight5HD)
    {
        self->ctx.weight5HDGM.SetGlobalBuffer(weight5HD.GetPhyAddr(0), weight5HD.GetSize());
    }
};

template <class Intf, uint32_t ImplType>
struct SetBias {
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::BiasT>& bias)
    {
        if ASCEND_IS_AIC_CONV {
            if constexpr (!Intf::isDeQuantFlag) {
                self->ctx.biasgm.SetGlobalBuffer(bias.GetPhyAddr(0), bias.GetSize());
                self->ctx.isFirstIterate = true;
                self->ctx.enableBias = true;
            }
        }

        if ASCEND_IS_AIV_CONV {
            if constexpr (Intf::isDeQuantFlag) {
                self->ctx.biasgm.SetGlobalBuffer(bias.GetPhyAddr(0), bias.GetSize());
            }
        }
    }
};

template <class Intf, uint32_t ImplType>
struct SetScale {
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::ScaleT>& scale)
    {
        if ASCEND_IS_AIC_CONV {
            if constexpr (!Intf::isDeQuantFlag) {
                self->ctx.scalegm.SetGlobalBuffer(scale.GetPhyAddr(0), scale.GetSize());
                self->ctx.isFirstIterate = true;
                self->ctx.enableVectorQuant = true;
            }
        }

        if ASCEND_IS_AIV_CONV {
            if constexpr (Intf::isDeQuantFlag) {
                self->ctx.scalegm.SetGlobalBuffer(scale.GetPhyAddr(0), scale.GetSize());
            }
        }
    }
};

template <class Intf, uint32_t ImplType>
struct SetFixpipeParams {
    static __aicore__ inline void call(
        Intf* self,
        const Extendconv2dFixpipeParams<typename Intf::ScaleT, typename Intf::ReluWeightT, typename Intf::ClipValue0T,
                                        typename Intf::ClipValue1T>& fixpipeParams)
    {
        if ASCEND_IS_AIC_CONV {
            if (self->ctx.convTilingData->quantMode0 != static_cast<uint8_t>(QuantModeType::NO_QUANT)) {
                self->ctx.scalegm.SetGlobalBuffer(fixpipeParams.scale0.GetPhyAddr(0), fixpipeParams.scale0.GetSize());
                if (self->ctx.convTilingData->quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
                    self->ctx.deqScalar0 = fixpipeParams.scale0.GetValue(0);
                }
            }
            if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                float m2 = fixpipeParams.reluWeight0.GetValue(0);
                self->ctx.preReluScalar0 = reinterpret_cast<uint64_t&>(m2);
            } else if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                // copy from fixpipe paramIn to global tensor
                self->ctx.reluWeightGM.SetGlobalBuffer(fixpipeParams.reluWeight0.GetPhyAddr(0),
                                                       fixpipeParams.reluWeight0.GetSize());
            }
            if constexpr (Intf::isExtendConv2d) {
                if (self->ctx.convTilingData->dualOutput &&
                    self->ctx.convTilingData->quantMode1 != static_cast<uint8_t>(QuantModeType::NO_QUANT)) {
                    self->ctx.scale1gm.SetGlobalBuffer(fixpipeParams.scale1.GetPhyAddr(0),
                                                       fixpipeParams.scale1.GetSize());
                    if (self->ctx.convTilingData->quantMode1 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
                        self->ctx.deqScalar1 = fixpipeParams.scale1.GetValue(0);
                    }
                    if (self->ctx.convTilingData->reluMode1 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                        float m2 = fixpipeParams.reluWeight1.GetValue(0);
                        self->ctx.preReluScalar1 = reinterpret_cast<uint64_t&>(m2);
                    } else if (self->ctx.convTilingData->reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                        self->ctx.reluWeight1GM.SetGlobalBuffer(fixpipeParams.reluWeight1.GetPhyAddr(0),
                                                                fixpipeParams.reluWeight1.GetSize());
                    }
                }
                if (self->ctx.convTilingData->quantMode0 != static_cast<uint8_t>(QuantModeType::NO_QUANT) ||
                    self->ctx.convTilingData->quantMode1 != static_cast<uint8_t>(QuantModeType::NO_QUANT)) {
                    self->ctx.isFirstIterate = true;
                }
                if (self->ctx.convTilingData->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
                    self->ctx.convTilingData->quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                    self->ctx.enableVectorQuant = true;
                }
                if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU) ||
                    self->ctx.convTilingData->reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                    self->ctx.enableVectorRelu = true;
                }
                if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::CLOSE)) {
                    if (self->ctx.convTilingData->clipMode0 == static_cast<uint8_t>(ClipMode::SCALARCLIPRELU)) {
                        typename Intf::ClipValue0T clipMaxRaw = fixpipeParams.clipValue0.GetValue(0);
                        if constexpr (std::is_integral<typename Intf::OutputT>::value) {
                            int16_t clipMaxS16 = static_cast<int16_t>(clipMaxRaw);
                            self->ctx.clipValue0 = static_cast<uint64_t>(reinterpret_cast<uint16_t&>(clipMaxS16));
                        } else {
                            float16_t clipMaxHalf = static_cast<float16_t>(clipMaxRaw);
                            self->ctx.clipValue0 = static_cast<uint64_t>(reinterpret_cast<uint16_t&>(clipMaxHalf));
                        }
                    }
                }
            } else {
                if (self->ctx.convTilingData->quantMode0 != static_cast<uint8_t>(QuantModeType::NO_QUANT)) {
                    self->ctx.isFirstIterate = true;
                }
                if (self->ctx.convTilingData->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                    self->ctx.enableVectorQuant = true;
                }
            }
        }
    }
};

template <class Intf, uint32_t ImplType>
struct GetTensorC {
    template <template <typename> class TensorTypeT, const FixpipeConfig& config, bool sync = true>
    static __aicore__ inline void call(Intf* self, const TensorTypeT<typename Intf::OutputT>& output,
                                       CopyUbInfo* ubInfo = nullptr, bool enSequentialWrite = false)
    {
        GlobalTensor<typename Intf::Output1T> output1;
        GetTensorC<Intf, ImplType>::call<TensorTypeT, config>(self, output, output1, ubInfo);
    }

    template <template <typename> class TensorTypeT, const FixpipeConfig& config, bool sync = true>
    static __aicore__ inline void call(Intf* self, const TensorTypeT<typename Intf::OutputT>& output0,
                                       const GlobalTensor<typename Intf::Output1T>& output1,
                                       CopyUbInfo* ubInfo = nullptr, bool enSequentialWrite = false)
    {
        if ASCEND_IS_AIC_CONV {
            self->ctx.copyOutIns.template CopyOut<TensorTypeT, config>(output0, ubInfo);
            if constexpr (Intf::isExtendConv2d) {
                if (self->ctx.convTilingData->dualOutput) {
                    self->ctx.copyOutIns1.template CopyOut<GlobalTensor, config>(output1, ubInfo);
                }
            }

            if constexpr (Intf::isInnerBatchFlag) {
                self->ctx.queueCL0.FreeTensor(self->ctx.cl0);
            }

            if (self->ctx.enableVectorQuant && !self->ctx.convTilingData->fixpParamsFullLoadFlag) {
                self->ctx.queueScaleL1.FreeTensor(self->ctx.scaleL1);
            }

            if (self->ctx.enableVectorRelu && !self->ctx.convTilingData->fixpParamsFullLoadFlag) {
                self->ctx.queueReluWeightL1.FreeTensor(self->ctx.reluWeightL1);
            }
        }
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
    template <template <typename> class TensorTypeT, const FixpipeConfig& config, bool sync = true>
    static __aicore__ inline void call(Intf* self, const TensorTypeT<typename Intf::OutputT>& output,
                                       IterateParam& iterParam, CopyUbInfo* ubInfo = nullptr,
                                       bool enSequentialWrite = false);

    template <template <typename> class TensorTypeT, const FixpipeConfig& config, bool sync = true>
    static __aicore__ inline void call(Intf* self, const TensorTypeT<typename Intf::OutputT>& output0,
                                       const GlobalTensor<typename Intf::Output1T>& output1, IterateParam& iterParam,
                                       CopyUbInfo* ubInfo = nullptr, bool enSequentialWrite = false);
#endif
};

template <class Intf, uint32_t ImplType>
struct ConvPreProcess {
    static __aicore__ inline void call(Intf* self)
    {
        if ASCEND_IS_AIC_CONV {
            if constexpr (!Intf::isDeQuantFlag) {
                if (self->ctx.convTilingData->biasFullLoadFlag && self->ctx.enableBias) {
                    self->ctx.biasL1 = self->ctx.queueBiasL1.template AllocTensor<typename Intf::BiasT>();
                    uint64_t biasLoadNum = self->ctx.singleCoreCo;
                    self->ctx.biasL1BlockStride = static_cast<uint32_t>(
                        AlignB(biasLoadNum * Intf::sizeOfBias, PADDING_ALIGN_SIZE) / Intf::sizeOfBias);
                    self->ctx.loadBiasL1Ins.LoadChannelWiseL1FullLoad(self->ctx.biasL1, self->ctx.biasgm, biasLoadNum,
                                                                      0);
                    self->ctx.queueBiasL1.EnQue(self->ctx.biasL1);
                    self->ctx.biasL1 = self->ctx.queueBiasL1.template DeQue<typename Intf::BiasT>();
                }
                if (self->ctx.convTilingData->fixpParamsFullLoadFlag) {
                    if (self->ctx.enableVectorQuant || self->ctx.enableVectorRelu) {
                        event_t eventId = static_cast<event_t>(self->ctx.pipe.FetchEventID(HardEvent::FIX_MTE2));
                        SetFlag<HardEvent::FIX_MTE2>(eventId);
                        WaitFlag<HardEvent::FIX_MTE2>(eventId);
                    }
                    uint64_t scaleLoadNum = self->ctx.singleCoreCo;
                    if (self->ctx.enableVectorQuant) {
                        self->ctx.scaleL1 = self->ctx.queueScaleL1.template AllocTensor<typename Intf::ScaleT>();
                        if constexpr (Intf::isExtendConv2d) {
                            // 首组一次性装载本核所有组的 scale，后续组由 fixpipe 的 groupOptIter
                            // 偏移直接索引 L1 已有数据。本分支位于 fixpParamsFullLoadFlag 门控内，
                            // 非 fullLoad 场景走 IterateBiasScale 每组重装载（L1 按单组分配、无组偏移）。
                            if (self->ctx.groupOptIter == 0) {
                                uint64_t scaleBlockCountExt = 1;
                                if constexpr (Intf::groupOptFlag && !Intf::groupOptPreloadFlag) {
                                    if (self->ctx.convTilingData->singleCoreGroupOpt > 1) {
                                        scaleBlockCountExt = self->ctx.convTilingData->singleCoreGroupOpt;
                                        // 组维尾核经 CalcDimData 逐核截断，真实组数小于
                                        // singleCoreGroupOpt，装载块数按真实组数截断，避免
                                        // 越过 scale 张量尾部读取 GM
                                        if (self->ctx.groupOptIterTotal != 0 &&
                                            self->ctx.groupOptIterTotal < scaleBlockCountExt) {
                                            scaleBlockCountExt = self->ctx.groupOptIterTotal;
                                        }
                                    }
                                }
                                if (self->ctx.convTilingData->quantMode0 ==
                                    static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                                    self->ctx.loadScaleL1Ins.LoadChannelWiseL1FullLoad(
                                        self->ctx.scaleL1, self->ctx.scalegm, scaleLoadNum, 0, scaleBlockCountExt);
                                }
                                if (self->ctx.convTilingData->quantMode1 ==
                                    static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                                    self->ctx.loadScaleL1Ins.LoadChannelWiseL1FullLoad(
                                        self->ctx.scaleL1[self->ctx.scale1L1offset], self->ctx.scale1gm, scaleLoadNum,
                                        0, scaleBlockCountExt);
                                }
                            }
                        } else if constexpr (Intf::isConv3D) {
                            // conv3D 的组推进走 DealFixpiepParams 的 GM 逐组重指（SetScale），
                            // fixpipe 经 GetScaleL1Addr 恒从 L1 头部索引，每组重装载当前组单块即可，
                            // 无需多块（多块会越过本核组段读 GM 且消费不到）
                            self->ctx.loadScaleL1Ins.LoadChannelWiseL1FullLoad(self->ctx.scaleL1, self->ctx.scalegm,
                                                                               scaleLoadNum, 0, 1);
                        } else {
                            // quant_conv2d 的 GetScaleL1Addr 以 groupOptIter×singleCoreCo 偏移索引 L1
                            // 驻留数据（与本分支同处 fixpParamsFullLoadFlag 门控内），
                            // 仅首组时 GM 基址尚未被 DealFixpiepParams 推进、一次装载本核全部组，
                            // 后续组直接消费驻留数据；若每组重装载，装载基址随组前移会与
                            // L1 组偏移叠加（读到组 2g 的数据），且末核越过 scale 张量尾部
                            if (self->ctx.groupOptIter == 0) {
                                uint64_t scaleBlockCount = 1;
                                if constexpr (Intf::groupOptFlag && !Intf::groupOptPreloadFlag) {
                                    if (self->ctx.convTilingData->singleCoreGroupOpt > 1) {
                                        scaleBlockCount = self->ctx.convTilingData->singleCoreGroupOpt;
                                        // 组维尾核真实组数小于 singleCoreGroupOpt（CalcDimData 逐核截断），
                                        // 装载块数按真实组数截断，避免越过 scale 张量尾部读 GM
                                        // （与 extend 分支同源）
                                        if (self->ctx.groupOptIterTotal != 0 &&
                                            self->ctx.groupOptIterTotal < scaleBlockCount) {
                                            scaleBlockCount = self->ctx.groupOptIterTotal;
                                        }
                                    }
                                }
                                self->ctx.loadScaleL1Ins.LoadChannelWiseL1FullLoad(self->ctx.scaleL1, self->ctx.scalegm,
                                                                                   scaleLoadNum, 0, scaleBlockCount);
                            }
                        }
                        self->ctx.queueScaleL1.EnQue(self->ctx.scaleL1);
                        self->ctx.scaleL1 = self->ctx.queueScaleL1.template DeQue<typename Intf::ScaleT>();
                    }
                    if constexpr (Intf::isExtendConv2d) {
                        if (self->ctx.enableVectorRelu) {
                            self->ctx.reluWeightL1 = self->ctx.queueReluWeightL1
                                                         .template AllocTensor<typename Intf::ReluWeightT>();
                            if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                                self->ctx.loadReluWeightL1Ins.LoadChannelWiseL1FullLoad(
                                    self->ctx.reluWeightL1, self->ctx.reluWeightGM, scaleLoadNum, 0);
                            }
                            if (self->ctx.convTilingData->reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                                self->ctx.loadReluWeightL1Ins.LoadChannelWiseL1FullLoad(
                                    self->ctx.reluWeightL1[self->ctx.reluWeight1L1offset], self->ctx.reluWeight1GM,
                                    scaleLoadNum, 0);
                            }
                            if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::CLOSE)) {
                                self->ctx.queueReluWeightL1.EnQue(self->ctx.reluWeightL1);
                                self->ctx.reluWeightL1 = self->ctx.queueReluWeightL1
                                                             .template DeQue<typename Intf::ReluWeightT>();
                            }
                        }
                    }
                    if (self->ctx.enableVectorQuant || self->ctx.enableVectorRelu) {
                        event_t eventId = static_cast<event_t>(self->ctx.pipe.FetchEventID(HardEvent::MTE2_FIX));
                        SetFlag<HardEvent::MTE2_FIX>(eventId);
                        WaitFlag<HardEvent::MTE2_FIX>(eventId);
                    }
                }
            }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
            SetFixpipePreQuantFlag(self->ctx.deqScalar0);
            if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                FixPipeReluAlphaBitModeParams leakyReluParam;
                leakyReluParam.SetPreValue(static_cast<uint32_t>(self->ctx.preReluScalar0));
                SetFixPipeReluAlpha(leakyReluParam);
            }
            if (self->ctx.convTilingData->clipMode0 == static_cast<uint8_t>(ClipMode::SCALARCLIPRELU)) {
                FixpipeClipReluParams<uint16_t, uint16_t> clipReluParam;
                clipReluParam.preValue = (static_cast<uint16_t>(self->ctx.clipValue0));
                SetFixPipeClipRelu(clipReluParam);
            }
#endif
        }
        self->ctx.cl0PingPongFlag = 0;
    }
};

template <class Intf, uint32_t ImplType>
struct ConvPostProcess {
    static __aicore__ inline void call(Intf* self)
    {
        if ASCEND_IS_AIC_CONV {
            if constexpr (!Intf::isDeQuantFlag) {
                if (self->ctx.convTilingData->biasFullLoadFlag && self->ctx.enableBias) {
                    self->ctx.queueBiasL1.FreeTensor(self->ctx.biasL1);
                }
                if (self->ctx.convTilingData->fixpParamsFullLoadFlag && self->ctx.enableVectorQuant) {
                    self->ctx.queueScaleL1.FreeTensor(self->ctx.scaleL1);
                }
            }
            if (self->ctx.convTilingData->fixpParamsFullLoadFlag && self->ctx.enableVectorRelu) {
                self->ctx.queueReluWeightL1.FreeTensor(self->ctx.reluWeightL1);
            }

            if constexpr (Intf::isMPreLoad) {
                self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
            }

            self->ctx.isFirstIterate = true;
        }
    }
};

template <class Intf, uint32_t ImplType>
struct IterateAll {
    template <bool sync = true>
    static __aicore__ inline bool call(Intf* self, const GlobalTensor<typename Intf::OutputT>& output,
                                       bool enPartialSum = false)
    {
        GlobalTensor<typename Intf::Output1T> output1; // fake output1 tensor
        return IterateAll<Intf, ImplType>::call(self, output, output1, enPartialSum);
    }

    template <bool sync = true>
    static __aicore__ inline bool call(Intf* self, const GlobalTensor<typename Intf::OutputT>& output0,
                                       const GlobalTensor<typename Intf::Output1T>& output1, bool enPartialSum = false)
    {
        ConvPreProcess<Intf, ImplType>::call(self);

        if ASCEND_IS_AIV_CONV {
            if constexpr (Intf::isDeQuantFlag) {
                self->ctx.dequantUB2GmTools.SetOutputGm(output0);
            }
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 5162)
        IterateProcess(self, output0, output1, enPartialSum);
#else
        IterateParam iterParam;
        Iterate<Intf, ImplType>::InitIterParam(self, iterParam);
        IterateProcess(self, output0, output1, iterParam, enPartialSum);
#endif
        ConvPostProcess<Intf, ImplType>::call(self);

        return false;
    }

    template <bool sync = true>
    static __aicore__ inline void IterateProcess(Intf* self, const GlobalTensor<typename Intf::OutputT>& output0,
                                                 const GlobalTensor<typename Intf::Output1T>& output1,
                                                 bool enPartialSum = false)
    {
        while (Iterate<Intf, ImplType>::call(self, enPartialSum)) {
            if ASCEND_IS_AIC_CONV {
                if constexpr (Intf::isDeQuantFlag) {
                    self->ctx.dequantL0C2UBTools.CopyOut();
                    self->ctx.queueCL0.FreeTensor(self->ctx.cl0);
                } else if constexpr (Intf::isExtendConv2d) {
                    IterateAll<Intf, ImplType>::GetExtendTensorC(self, output0, output1);
                } else if constexpr (Intf::formatOutput == ConvFormat::NDHWC ||
                                     Intf::formatOutput == ConvFormat::NHWC) {
                    if constexpr (Intf::isFixedPoint) {
                        GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_ROW_MAJOR_FIXED_POINT, sync>(
                            self, output0);
                    } else {
                        GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_ROW_MAJOR, sync>(self, output0);
                    }
                } else {
                    if constexpr (Intf::isFixedPoint) {
                        GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_COLUMN_MAJOR_FIXED_POINT, sync>(
                            self, output0);
                    } else {
                        GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_COLUMN_MAJOR, sync>(self, output0);
                    }
                }
            }
        }
    }

    template <bool sync = true>
    static __aicore__ inline void GetExtendTensorC(Intf* self, const GlobalTensor<typename Intf::OutputT>& output0,
                                                   const GlobalTensor<typename Intf::Output1T>& output1)
    {
        if constexpr (Intf::formatOutput == ConvFormat::NHWC) {
            if constexpr (Intf::isFixedPoint) {
                if (self->ctx.convTilingData->dualOutput) {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_ROW_MAJOR_FIXED_POINT, sync>(
                        self, output0, output1);
                } else {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_ROW_MAJOR_FIXED_POINT, sync>(self,
                                                                                                             output0);
                }
            } else {
                if (self->ctx.convTilingData->dualOutput) {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_ROW_MAJOR, sync>(self, output0,
                                                                                                 output1);
                } else {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_ROW_MAJOR, sync>(self, output0);
                }
            }
        } else {
            if constexpr (Intf::isFixedPoint) {
                if (self->ctx.convTilingData->dualOutput) {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_COLUMN_MAJOR_FIXED_POINT, sync>(
                        self, output0, output1);
                } else {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_COLUMN_MAJOR_FIXED_POINT, sync>(
                        self, output0);
                }
            } else {
                if (self->ctx.convTilingData->dualOutput) {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_COLUMN_MAJOR, sync>(self, output0,
                                                                                                    output1);
                } else {
                    GetTensorC<Intf, ImplType>::template call<GlobalTensor, CFG_COLUMN_MAJOR, sync>(self, output0);
                }
            }
        }
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
    template <bool sync = true>
    static __aicore__ inline void IterateProcess(Intf* self, const GlobalTensor<typename Intf::OutputT>& output0,
                                                 const GlobalTensor<typename Intf::Output1T>& output1,
                                                 IterateParam& iterParam, bool enPartialSum = false);

    template <bool sync = true>
    static __aicore__ inline void GetExtendTensorC(Intf* self, const GlobalTensor<typename Intf::OutputT>& output0,
                                                   const GlobalTensor<typename Intf::Output1T>& output1,
                                                   IterateParam& iterParam);
#endif
};

template <class Intf, uint32_t ImplType>
struct End {
    static __aicore__ inline void call(Intf* self)
    {
        if ASCEND_IS_AIC_CONV {
            self->ctx.queueAL1.FreeAllEvent();
            if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::OPEN_WEIGHT_BY_PASS)) {
                self->ctx.queueBL1.FreeAllEvent();
            }
            if constexpr (!Intf::isDeQuantFlag) {
                self->ctx.queueBiasL1.FreeAllEvent();
                self->ctx.queueScaleL1.FreeAllEvent();
                self->ctx.queueReluWeightL1.FreeAllEvent();
                self->ctx.queueBiasBT.FreeAllEvent();
            }

            if constexpr (Intf::isInnerBatchFlag || Intf::isDeQuantFlag) {
                self->ctx.queueCL0.FreeAllEvent();
            }
            if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::CLOSE)) {
                if (self->ctx.convTilingData->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                    self->ctx.queueScaleFB.FreeAllEvent();
                }
            }
        }
        if constexpr (Intf::preFusionFlag) {
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(self->ctx.eventIdMte3ToMte1Ping);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE1>(self->ctx.eventIdMte3ToMte1Pong);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(self->ctx.eventIdMte1ToMte3Ping);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE1_MTE3>(self->ctx.eventIdMte1ToMte3Pong);
            if constexpr ((Intf::preFusionFlag && ConvParam::weightTiling == 0)) {
                self->ctx.queueBL1.FreeTensor(self->ctx.bl1);
            }
        }
    }
};

template <class Intf>
__aicore__ inline void InitBufferWithDoubleBuf(Intf* self)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 5162)
    self->ctx.pipe.InitBuffer(self->ctx.al0Buf, L0A_SIZE);
    self->ctx.wholeAl0Tensor = self->ctx.al0Buf.template Get<typename Intf::FmapT>();
#endif
    self->ctx.pipe.InitBuffer(self->ctx.bl0Buf, L0B_SIZE);
    self->ctx.wholeBl0Tensor = self->ctx.bl0Buf.template Get<typename Intf::WeightT>();

    int8_t cl0db = (self->ctx.convTilingData->pBufferFlag & 0x04) >> 2;
    if constexpr (Intf::isInnerBatchFlag || Intf::isDeQuantFlag) {
        uint64_t cl0Spacesize = self->ctx.convTilingData->mStep * self->ctx.convTilingData->nL0;
        if constexpr (Intf::isInnerBatchFlag) {
            cl0Spacesize *= self->ctx.convTilingData->innerBatch;
        }
        if (!cl0db) {
            self->ctx.pipe.InitBuffer(self->ctx.queueCL0, 1, cl0Spacesize * Intf::sizeOfL0c);
        } else {
            self->ctx.pipe.InitBuffer(self->ctx.queueCL0, DOUBLE_BUF, cl0Spacesize * Intf::sizeOfL0c);
        }
    } else {
        self->ctx.pipe.InitBuffer(self->ctx.l0cBuf, L0C_SIZE);
        self->ctx.wholeCl0Tensor = self->ctx.l0cBuf.template Get<typename Intf::L0cT>();
        if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::CLOSE)) {
            self->ctx.wholeL1ResTensor = self->ctx.l0cBuf.template Get<typename Intf::OutputT>();
        }
    }

    if (!((self->ctx.convTilingData->pBufferFlag & AL1_DB_IDX) >> AL1_DB_OFFSET)) {
        self->ctx.pipe.InitBuffer(self->ctx.queueAL1, 1, self->ctx.convTilingData->aL1SpaceSize);
    } else {
        self->ctx.pipe.InitBuffer(self->ctx.queueAL1, DOUBLE_BUF, self->ctx.convTilingData->aL1SpaceSize);
    }

    if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::OPEN_WEIGHT_BY_PASS)) {
        if constexpr (!Intf::bL1DBFlag) {
            self->ctx.pipe.InitBuffer(self->ctx.queueBL1, 1, self->ctx.bL1SpaceSize * Intf::sizeOfWeight);
        } else {
            if constexpr (Intf::weightUbTrans || Intf::groupOptPreloadFlag) {
                self->ctx.pipe.InitBuffer(self->ctx.bL1TBuf, self->ctx.bL1SpaceSize * DOUBLE_BUF * Intf::sizeOfWeight);
                self->ctx.bL1Tensor = self->ctx.bL1TBuf.template Get<typename Intf::WeightT>();
            } else {
                self->ctx.pipe.InitBuffer(self->ctx.queueBL1, DOUBLE_BUF, self->ctx.bL1SpaceSize * Intf::sizeOfWeight);
            }
        }
    }

    if constexpr (Intf::isDeQuantFlag) {
        self->ctx.pipe.InitBuffer(self->ctx.mmadResUbBuf,
                                  self->ctx.convTilingData->mUB * self->ctx.convTilingData->nUB * Intf::sizeOfL0c);
        self->ctx.mmadResUbTensor = self->ctx.mmadResUbBuf.template Get<typename Intf::L0cT>();
    }
}

template <class Intf>
__aicore__ inline void InitBuffer(Intf* self)
{
    self->ctx.bL1SpaceSize = self->ctx.convTilingData->nBL1 * self->ctx.convTilingData->kBL1;

    InitBufferWithDoubleBuf<Intf>(self);

    if constexpr (!Intf::isDeQuantFlag) {
        if (self->ctx.convTilingData->hasBias) {
            uint64_t biasl1Spacesize = self->ctx.convTilingData->biasFullLoadFlag ?
                                           AlignB(self->ctx.singleCoreCo * Intf::sizeOfBias,
                                                  BLOCK_L0_N * Intf::sizeOfBias) :
                                           self->ctx.convTilingData->nL0 * Intf::sizeOfBias;
            if constexpr (Intf::groupOptPreloadFlag) {
                if (self->ctx.convTilingData->biasFullLoadFlag) {
                    biasl1Spacesize = AlignB(self->ctx.convTilingData->orgCo * Intf::sizeOfBias,
                                             BLOCK_L0_N * Intf::sizeOfBias);
                }
            }
            uint64_t biasBTSpacesize = self->ctx.convTilingData->nL0;
            self->ctx.pipe.InitBuffer(self->ctx.queueBiasL1, 1, AlignB(biasl1Spacesize, C0_SIZE));
            self->ctx.pipe.InitBuffer(self->ctx.queueBiasBT, 1, AlignB(biasBTSpacesize * Intf::sizeOfL0c, BT_SIZE));
        }
    }

    if constexpr (Intf::isExtendConv2d) {
        if (self->ctx.convTilingData->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
            self->ctx.convTilingData->quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            uint64_t scaleL1SpaceSize = 0;
            uint64_t scale0L1Size = self->ctx.convTilingData->fixpParamsFullLoadFlag ?
                                        AlignB(self->ctx.singleCoreCo * Intf::sizeOfScale,
                                               BLOCK_L0_N * Intf::sizeOfScale) :
                                        self->ctx.convTilingData->nL0 * Intf::sizeOfScale;
            if constexpr (Intf::groupOptPreloadFlag) {
                if (self->ctx.convTilingData->fixpParamsFullLoadFlag) {
                    scale0L1Size = AlignB(self->ctx.convTilingData->orgCo * Intf::sizeOfScale,
                                          BLOCK_L0_N * Intf::sizeOfScale);
                }
            } else if constexpr (Intf::groupOptFlag) {
                if (self->ctx.convTilingData->fixpParamsFullLoadFlag &&
                    self->ctx.convTilingData->singleCoreGroupOpt > 1) {
                    scale0L1Size = AlignB(static_cast<uint64_t>(self->ctx.convTilingData->singleCoreGroupOpt) *
                                              self->ctx.convTilingData->singleCoreCo * Intf::sizeOfScale,
                                          BLOCK_L0_N * Intf::sizeOfScale);
                }
            }
            if (self->ctx.convTilingData->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                scaleL1SpaceSize += scale0L1Size;
                if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::CLOSE)) {
                    uint64_t scaleFBSize = AlignB(self->ctx.convTilingData->nL0 * Intf::sizeOfScale, C0_SIZE);
                    self->ctx.pipe.InitBuffer(self->ctx.queueScaleFB, 1, scaleFBSize);
                }
            }
            if (self->ctx.convTilingData->quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                self->ctx.scale1L1offset = scaleL1SpaceSize / Intf::sizeOfScale;
                scaleL1SpaceSize += scale0L1Size;
            }
            self->ctx.pipe.InitBuffer(self->ctx.queueScaleL1, 1, AlignB(scaleL1SpaceSize, C0_SIZE));
        }
        if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU) ||
            self->ctx.convTilingData->reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            uint32_t reluWeightL1SpaceSize = 0;
            uint32_t reluWeight0L1Size = self->ctx.convTilingData->fixpParamsFullLoadFlag ?
                                             AlignB(self->ctx.singleCoreCo * Intf::sizeOfReluWeight,
                                                    BLOCK_L0_N * Intf::sizeOfReluWeight) :
                                             self->ctx.convTilingData->nL0 * Intf::sizeOfReluWeight;
            if (self->ctx.convTilingData->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                reluWeightL1SpaceSize += reluWeight0L1Size;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)
                uint64_t reluFBSize = AlignB(self->ctx.convTilingData->nL0 * Intf::sizeOfReluWeight,
                                             DST_MEM_BLOCK_PRE_RELU_UINT);
                self->ctx.pipe.InitBuffer(self->ctx.queueReluWeightFB, 1, reluFBSize);
#endif
            }
            if (self->ctx.convTilingData->reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                self->ctx.reluWeight1L1offset = reluWeightL1SpaceSize / Intf::sizeOfReluWeight;
                reluWeightL1SpaceSize += reluWeight0L1Size;
            }
            self->ctx.pipe.InitBuffer(self->ctx.queueReluWeightL1, 1, AlignB(reluWeightL1SpaceSize, C0_SIZE));
        }
    } else if constexpr (Intf::isQuantScene) {
        if (self->ctx.convTilingData->hasScale != 0) {
            uint64_t scaleL1SpaceSize = self->ctx.convTilingData->fixpParamsFullLoadFlag ?
                                            AlignB(self->ctx.singleCoreCo * Intf::sizeOfScale,
                                                   BLOCK_L0_N * Intf::sizeOfScale) :
                                            self->ctx.convTilingData->nL0 * Intf::sizeOfScale;
            if constexpr (Intf::groupOptPreloadFlag) {
                if (self->ctx.convTilingData->fixpParamsFullLoadFlag) {
                    scaleL1SpaceSize = AlignB(self->ctx.convTilingData->orgCo * Intf::sizeOfScale,
                                              BLOCK_L0_N * Intf::sizeOfScale);
                }
            } else if constexpr (Intf::groupOptFlag) {
                if (self->ctx.convTilingData->fixpParamsFullLoadFlag &&
                    self->ctx.convTilingData->singleCoreGroupOpt > 1) {
                    scaleL1SpaceSize = AlignB(static_cast<uint64_t>(self->ctx.convTilingData->singleCoreGroupOpt) *
                                                  self->ctx.convTilingData->singleCoreCo * Intf::sizeOfScale,
                                              BLOCK_L0_N * Intf::sizeOfScale);
                }
            }
            self->ctx.pipe.InitBuffer(self->ctx.queueScaleL1, 1, AlignB(scaleL1SpaceSize, C0_SIZE));
        }
    }
}

template <class Intf>
__aicore__ inline void InitHf32Mode(Intf* self)
{
    if (self->ctx.convTilingData->hf32Enable) {
        SetHF32Mode(self->ctx.convTilingData->hf32Enable);
        SetHF32TransMode(self->ctx.convTilingData->hf32TransMode);
    } else {
        SetHF32Mode(0);
        SetHF32TransMode(0);
    }
}

template <class Intf>
__aicore__ inline void InitSubApiParams(Intf* self)
{
    self->ctx.loadBL1Ins.SetParams(self);
    self->ctx.loadAl1Ins.SetParams(self);
    self->ctx.loadAL0Ins.SetParams(self);
    self->ctx.loadBL0Ins.SetParams(self);
    self->ctx.madIns.SetParams(self);
    // reluWeight L1 tool is isExtendConv2d-only: missing SetParams leaves self_ null (aic err 271).
    if constexpr (Intf::isExtendConv2d) {
        self->ctx.loadReluWeightL1Ins.SetParams(self);
    }
    if constexpr (!Intf::isDeQuantFlag) {
        self->ctx.loadBiasL1Ins.SetParams(self);
        self->ctx.loadScaleL1Ins.SetParams(self);
        self->ctx.loadBiasBTIns.SetParams(self);
        self->ctx.copyOutIns.SetParams(self);
        if constexpr (Intf::isExtendConv2d) {
            self->ctx.copyOutIns1.SetParams(self);
            if constexpr (Intf::convToL1Mode != static_cast<int8_t>(ConvToL1::CLOSE)) {
                self->ctx.loadScaleFBIns.SetParams(self);
                self->ctx.loadReluWeightFBIns.SetParams(self);
            }
        }
    } else {
        self->ctx.dequantL0C2UBTools.SetParams(self);
    }
}

} // namespace ConvFunc
#endif

/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#ifndef __FUSED_GDN_CONV_QKV_GATE_KERNEL_H__
#define __FUSED_GDN_CONV_QKV_GATE_KERNEL_H__

#include <cstdint>

#include "fused_gdn_conv_qkv_gate_tiling_data.h"
#include "kernel_operator.h"
#include <pto/pto-inst.hpp>

namespace NsFusedGdnConvQkvGate {

using namespace AscendC;

// All UB math runs through the register-level API (AscendC::Reg, a.k.a.
// MicroAPI) in full 64-lane beats, mirroring the arch35 kernels shipped in
// this repository (cross_attention, mega_gdn_inproj_*). The high-level
// LocalTensor math lowering is unreliable on this target: compiled builds
// fault with "scalar instruction accesses an invalid GM address" whenever a
// function large enough to spill its float constant pool is reached.
// Elements per GM<->UB staging chunk used by the cache-prefix snapshot phase.
constexpr int64_t kSnapChunk = 2048;
// Conservative UB tile: 8 tokens × 64 channels.  The tile is only enabled
// for long bf16/fp16 sequences; v2's exact scalar path handles short/FP32.
constexpr int64_t kLongTokenTile = 64;
// MTE (DataCopyPad) UB-source alignment requirement in bytes on this target.
constexpr int64_t kUbAlignBytes = 32;

// Cross-pipe handoff for buffers used outside the normal TQue protocol.
template <HardEvent event>
__aicore__ inline void FgdHandoff()
{
    auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

// Scalar GM reads wider than 2 bytes fault on this target (4-byte loads die
// with "scalar instruction accesses an invalid GM address"); assemble wider
// values from uint16 loads, which are verified to work (tiling reads).
__aicore__ inline int32_t FgdRdI32(__gm__ const void *base, int64_t idx)
{
    const __gm__ uint16_t *u = (const __gm__ uint16_t *)base;
    return static_cast<int32_t>(u[idx * 2]) | (static_cast<int32_t>(u[idx * 2 + 1]) << 16);
}

__aicore__ inline uint8_t FgdRdU8(__gm__ const void *base, int64_t idx)
{
    const __gm__ uint16_t *u = (const __gm__ uint16_t *)base;
    const uint16_t v = u[idx >> 1];
    return static_cast<uint8_t>((v >> ((idx & 1) * 8)) & 0xFFu);
}

// Widen a 16-bit UB row to fp32: dst(f32) <- src(T), count elems.
template <typename T>
__aicore__ inline void VWiden(LocalTensor<float> dst, LocalTensor<T> src, int64_t count)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    Cast(dst, src, RoundMode::CAST_NONE, static_cast<uint32_t>(count));
#else
    (void)dst; (void)src; (void)count;
#endif
}

// Scalar bit-cast helpers (safe on this target; vector APIs proved racy).
union FgdBits32 { uint32_t u; float f; };

__aicore__ inline float FgdBf16ToF32(uint16_t h)
{
    FgdBits32 b; b.u = static_cast<uint32_t>(h) << 16; return b.f;
}

__aicore__ inline uint16_t FgdF32ToBf16(float f)
{
    FgdBits32 b; b.f = f;
    uint32_t u = b.u;
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7fffU + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Bit-preserving store of a bf16/half bit pattern into a 16-bit tensor slot.
template <typename T2>
__aicore__ inline void FgdSetBits(LocalTensor<T2> &t, int64_t idx, uint16_t bits)
{
    T2 v;
    *reinterpret_cast<uint16_t *>(&v) = bits;
    t.SetValue(idx, v);
}

// Scalar 2^f for f in [0,1), degree-6 minimax (max rel err ~2e-7).
__aicore__ inline float FgdExp2Poly(float f)
{
    return 0.99999993f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f +
        f * (0.00961813f + f * (0.00133268f + f * 0.00015402f)))));
}

// Scalar e^x. The bit-field form below is only valid while the biased
// exponent stays in [1, 254] (i.e. -87.3 <= x <= 88.7); outside that window the
// shifted field would wrap into the sign/mantissa bits and produce garbage.
// Clamp explicitly: deep-negative underflows to +0, large-positive overflows
// to +inf, matching the hardware Exp unit's saturation behavior used by the
// vector paths.
__aicore__ inline float FgdFastExp(float x)
{
    if (x < -87.3f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        FgdBits32 inf;
        inf.u = 0x7F800000u;
        return inf.f;
    }
    float t = x * 1.4426950408889634f;
    int n = t < 0.0f ? (int)(t - 0.9999999f) : (int)t;
    float f = t - (float)n;
    FgdBits32 e;
    e.u = static_cast<uint32_t>(n + 127) << 23;
    return FgdExp2Poly(f) * e.f;
}

// Scalar reciprocal via exponent-bit initial guess plus three Newton steps.
// Callers must pass d in [1, 2] (see FgdSilu), where the iteration converges.
__aicore__ inline float FgdFastRcp(float d)
{
    FgdBits32 b;
    b.f = d;
    b.u = 0x7EF127EAu - b.u;
    float r = b.f;
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    r = r * (2.0f - d * r);
    return r;
}

// Numerically stable scalar SiLU(x) = x * sigmoid(x), valid over the full fp32
// range. Both exponent arguments are clamped to (-inf, 0]: exp(min(x, 0)) keeps
// the numerator in [0, 1] and exp(-|x|) keeps the denominator in [1, 2], so no
// oversized intermediate exponent is ever formed. Large-positive x loses only
// x*exp(-x) (< 2e-37) against the ideal x/(1+exp(-x)); large-negative x
// underflows the numerator to (signed) zero, matching the sigmoid limit.
__aicore__ inline float FgdSilu(float x)
{
    const float neg = x < 0.0f ? x : 0.0f;           // min(x, 0)
    const float ax = x < 0.0f ? -x : x;              // |x|
    const float num = FgdFastExp(neg);               // exp(min(x,0)) in [0,1]
    const float den = 1.0f + FgdFastExp(-ax);        // 1 + exp(-|x|) in [1,2]
    return x * num * FgdFastRcp(den);
}

// fp16 <-> fp32 bit conversions (the half dtype cannot be decoded with the
// bf16 shift; expand sign/exponent/mantissa explicitly).
__aicore__ inline float FgdF16ToF32(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t man = static_cast<uint32_t>(h) & 0x3FFu;
    FgdBits32 b;
    if (exp == 0) {
        if (man == 0) {
            b.u = sign;
            return b.f;
        }
        float v = static_cast<float>(static_cast<int32_t>(man)) * 5.9604644775390625e-8f;
        return sign != 0u ? -v : v;
    }
    if (exp == 31) {
        b.u = sign | 0x7F800000u | (man << 13);
        return b.f;
    }
    b.u = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    return b.f;
}

__aicore__ inline uint16_t FgdF32ToF16(float f)
{
    FgdBits32 b;
    b.f = f;
    uint32_t u = b.u;
    uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t man = u & 0x7FFFFFu;
    if (exp == 0xFF) {
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        uint32_t m = (man | 0x800000u) >> (1 - e);
        return static_cast<uint16_t>(sign | ((m + 0x1000u) >> 13));
    }
    uint32_t hm = man >> 13;
    uint16_t r = static_cast<uint16_t>(sign | (static_cast<uint16_t>(e) << 10) | static_cast<uint16_t>(hm));
    uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
        r = static_cast<uint16_t>(r + 1u);
    }
    return r;
}

// 16-bit widen/narrow dispatch by dtype identity (the bfloat16 class's own
// conversion path uses reinterpret casts that aicore forbids).
__aicore__ inline float FgdWiden16(uint16_t bits, const bfloat16_t &)
{
    return FgdBf16ToF32(bits);
}

__aicore__ inline float FgdWiden16(uint16_t bits, const half &)
{
    return FgdF16ToF32(bits);
}

__aicore__ inline uint16_t FgdNarrow16(float v, const bfloat16_t &)
{
    return FgdF32ToBf16(v);
}

__aicore__ inline uint16_t FgdNarrow16(float v, const half &)
{
    return FgdF32ToF16(v);
}

// Dtype-aware scalar load: element index in T units; fp32 reassembles two
// u16 halves, 16-bit dtypes decode their own bit layout.
template <typename T>
__aicore__ inline float FgdLoadF(const __gm__ uint16_t *u, int64_t idx, const T &)
{
    if constexpr (sizeof(T) == 4) {
        FgdBits32 b;
        b.u = static_cast<uint32_t>(u[2 * idx]) | (static_cast<uint32_t>(u[2 * idx + 1]) << 16);
        return b.f;
    } else {
        return FgdWiden16(u[idx], T{});
    }
}

// Dtype-aware scalar store into a UB tensor slot.
template <typename T2>
__aicore__ inline void FgdStoreF(LocalTensor<T2> &t, int64_t idx, float v, const T2 &)
{
    if constexpr (sizeof(T2) == 4) {
        t.SetValue(idx, v);
    } else {
        FgdSetBits(t, idx, FgdNarrow16(v, T2{}));
    }
}

// Orders vector-pipe activity (no-op barrier on this target).
__aicore__ inline void VLoadAfterStore()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
    pipe_barrier(PIPE_V);
#endif
}

// Hardware FFTS cross-core barrier for AIV-only launches, the pattern used by
// the repository's mega_gdn kernels on this target (the built-in SyncAll
// faults with an invalid-GM scalar access here).
__aicore__ inline void SyncAllAiv()
{
    pipe_barrier(PIPE_ALL);
    // The hand-rolled ffts_cross_core_sync/wait_flag_dev pair faults on this
    // A5-class target ("scalar instruction accesses an invalid GM address");
    // the official PTO SYNCALL is the supported AIV-only barrier.
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
}

// Gate math on the gate row block via high-level tensor ops. The Reg/Mapi
// layer only exists for __NPU_ARCH__ 3510; this A3 target compiles as 2201.
// tmpT provides 4 x cap fp32 scratch lanes (fA, fB, fT, ones).
template <typename T>
class FusedGdnConvQkvGateOp {
public:
    __aicore__ inline FusedGdnConvQkvGateOp() = default;

    __aicore__ inline void Init(GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens,
        GM_ADDR convReadIndices, GM_ADDR convWriteIndices, GM_ADDR initialState, GM_ADDR a, GM_ADDR b, GM_ADDR aLog,
        GM_ADDR dtBias, GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut, GM_ADDR convCacheOut,
        GM_ADDR workspace, const __gm__ uint16_t *th)
    {
        (void)workspace;

        // The 8-byte global load via __gm__ int64_t * reads zeros on this
        // target, while 2-byte loads return the real bytes; assemble each
        // field from four 2-byte loads. (Raw GM reads verified by probe.)
        numTokens_ = (int64_t)th[0] | ((int64_t)th[1] << 16) | ((int64_t)th[2] << 32) | ((int64_t)th[3] << 48);
        numSeqs_ = (int64_t)th[4] | ((int64_t)th[5] << 16) | ((int64_t)th[6] << 32) | ((int64_t)th[7] << 48);
        convDim_ = (int64_t)th[8] | ((int64_t)th[9] << 16) | ((int64_t)th[10] << 32) | ((int64_t)th[11] << 48);
        keyDim_ = (int64_t)th[12] | ((int64_t)th[13] << 16) | ((int64_t)th[14] << 32) | ((int64_t)th[15] << 48);
        valueDim_ = (int64_t)th[16] | ((int64_t)th[17] << 16) | ((int64_t)th[18] << 32) | ((int64_t)th[19] << 48);
        hv_ = (int64_t)th[20] | ((int64_t)th[21] << 16) | ((int64_t)th[22] << 32) | ((int64_t)th[23] << 48);
        kernelSize_ = (int64_t)th[24] | ((int64_t)th[25] << 16) | ((int64_t)th[26] << 32) | ((int64_t)th[27] << 48);
        cacheHist_ = (int64_t)th[28] | ((int64_t)th[29] << 16) | ((int64_t)th[30] << 32) | ((int64_t)th[31] << 48);
        cacheStride_ = (int64_t)th[32] | ((int64_t)th[33] << 16) | ((int64_t)th[34] << 32) | ((int64_t)th[35] << 48);
        colOff_ = (int64_t)th[36] | ((int64_t)th[37] << 16) | ((int64_t)th[38] << 32) | ((int64_t)th[39] << 48);
        chanBlock_ = (int64_t)th[44] | ((int64_t)th[45] << 16) | ((int64_t)th[46] << 32) | ((int64_t)th[47] << 48);
        blocksPerSeq_ = (int64_t)th[48] | ((int64_t)th[49] << 16) | ((int64_t)th[50] << 32) | ((int64_t)th[51] << 48);
        segLen_ = (int64_t)th[52] | ((int64_t)th[53] << 16) | ((int64_t)th[54] << 32) | ((int64_t)th[55] << 48);
        gateRows_ = (int64_t)th[56] | ((int64_t)th[57] << 16) | ((int64_t)th[58] << 32) | ((int64_t)th[59] << 48);
        computeGate_ = ((int64_t)th[60] | ((int64_t)th[61] << 16) | ((int64_t)th[62] << 32) | ((int64_t)th[63] << 48)) != 0;
        sysWsSize_ = (int64_t)th[64] | ((int64_t)th[65] << 16) | ((int64_t)th[66] << 32) | ((int64_t)th[67] << 48);
        needsSync_ = (int64_t)th[68] | ((int64_t)th[69] << 16) | ((int64_t)th[70] << 32) | ((int64_t)th[71] << 48);
        hist_ = kernelSize_ - 1;

        coreNum_ = static_cast<int64_t>(GetBlockNum());
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());

        if(sizeof(T)==2 && numSeqs_>0 && numTokens_<=4*numSeqs_ && numTokens_<=64 && kernelSize_<=4){
            for(int64_t w=512;w>=256;w/=2){if(keyDim_%w==0 && valueDim_%w==0 && numSeqs_*(convDim_/w)>=coreNum_){chanBlock_=w;blocksPerSeq_=convDim_/w;break;}}
            gateRows_=Min64(gateRows_,Max64(numTokens_,1));
        }
        // UB element counts: buffer rows are aligned to 32-byte boundaries.
        chanAlign_ = AlignUp(chanBlock_, static_cast<int64_t>(32 / sizeof(T)));
        gateElems_ = gateRows_ * hv_;
        gateCap_ = AlignUp(gateElems_, 8);
        hvCap_ = AlignUp(hv_, 8);

        qkvGm_.SetGlobalBuffer((__gm__ T *)qkv);
        wGm_.SetGlobalBuffer((__gm__ T *)convWeight);
        cacheGm_.SetGlobalBuffer((__gm__ T *)convCache);
        cuPtr_ = (__gm__ const int32_t *)cuSeqlens;
        riPtr_ = (__gm__ const int32_t *)convReadIndices;
        wiPtr_ = (__gm__ const int32_t *)convWriteIndices;
        iniPtr_ = (__gm__ const uint8_t *)initialState;
        aGm_.SetGlobalBuffer((__gm__ T *)a);
        bGm_.SetGlobalBuffer((__gm__ T *)b);
        aLogGm_.SetGlobalBuffer((__gm__ float *)aLog);
        dtBiasGm_.SetGlobalBuffer((__gm__ float *)dtBias);
        aU16_ = reinterpret_cast<const __gm__ uint16_t *>(a);
        bU16_ = reinterpret_cast<const __gm__ uint16_t *>(b);
        aLogU16_ = reinterpret_cast<const __gm__ uint16_t *>(aLog);
        dtBiasU16_ = reinterpret_cast<const __gm__ uint16_t *>(dtBias);
        qOutGm_.SetGlobalBuffer((__gm__ T *)qOut);
        kOutGm_.SetGlobalBuffer((__gm__ T *)kOut);
        vOutGm_.SetGlobalBuffer((__gm__ T *)vOut);
        gOutGm_.SetGlobalBuffer((__gm__ T *)gOut);
        betaOutGm_.SetGlobalBuffer((__gm__ T *)betaOut);
        cacheOutGm_.SetGlobalBuffer((__gm__ T *)convCacheOut);

        if constexpr(sizeof(T)==2){pipe_.InitBuffer(tileRaw_,(kLongTokenTile+7)*64*2);pipe_.InitBuffer(tileF_,(kLongTokenTile+7)*64*4);pipe_.InitBuffer(tileA_,kLongTokenTile*64*4);pipe_.InitBuffer(tileT_,kLongTokenTile*64*4);pipe_.InitBuffer(tileOut_,kLongTokenTile*64*2);pipe_.InitBuffer(tileW_,Max64(8*128,kernelSize_*chanBlock_)*4);}
        pipe_.InitBuffer(xQue_, 2, chanAlign_ * sizeof(T));
        pipe_.InitBuffer(wQue_, 1, kernelSize_ * chanAlign_ * sizeof(T));
        pipe_.InitBuffer(outQue_, 2, chanAlign_ * sizeof(T));

        pipe_.InitBuffer(gaQue_, 2, gateCap_ * sizeof(T));
        pipe_.InitBuffer(gbQue_, 1, gateCap_ * sizeof(T));
        pipe_.InitBuffer(aLogBuf_, gateCap_ * sizeof(float));
        pipe_.InitBuffer(dtBiasBuf_, gateCap_ * sizeof(float));
        pipe_.InitBuffer(fABuf_, gateCap_ * sizeof(float));
        pipe_.InitBuffer(fBBuf_, gateCap_ * sizeof(float));
        pipe_.InitBuffer(fTBuf_, gateCap_ * sizeof(float));
        pipe_.InitBuffer(fOBuf_, gateCap_ * sizeof(float));
        pipe_.InitBuffer(cvXBuf_, 64 * sizeof(float));
        pipe_.InitBuffer(cvWBuf_, 64 * sizeof(float));
        pipe_.InitBuffer(cvAccBuf_, 64 * sizeof(float));
        pipe_.InitBuffer(cvTnBuf_, 64 * sizeof(float));
        pipe_.InitBuffer(gStQue_, 1, gateCap_ * sizeof(T));
        pipe_.InitBuffer(bStQue_, 1, gateCap_ * sizeof(T));

        aLogUb_ = aLogBuf_.Get<float>();
        dtBiasUb_ = dtBiasBuf_.Get<float>();
        fAUb_ = fABuf_.Get<float>();
        fBUb_ = fBBuf_.Get<float>();
        fTUb_ = fTBuf_.Get<float>();
        fOUb_ = fOBuf_.Get<float>();
        cvXUb_ = cvXBuf_.Get<float>();
        cvWUb_ = cvWBuf_.Get<float>();
        cvAccUb_ = cvAccBuf_.Get<float>();
        cvTnUb_ = cvTnBuf_.Get<float>();




    }

    __aicore__ inline void Process()
    {
        if (numTokens_ <= 0 || numSeqs_ <= 0) {
            return;
        }
        // One core owns all segments of a (sequence,channel block), in order.
        // Different channel blocks never touch the same cache elements.
        for(int64_t item=blockIdx_;item<numSeqs_*blocksPerSeq_;item+=coreNum_){
            seq_=item/blocksPerSeq_;blk_=item%blocksPerSeq_;
            const int64_t len=SeqLen(seq_);
            for(seg_=0;seg_<CeilDiv(len,segLen_);++seg_) ProcessConvItem();
        }
        for(int64_t gb=blockIdx_;gb<CeilDiv(numTokens_,gateRows_);gb+=coreNum_) ProcessGateBlock(gb);
    }

private:
    __aicore__ inline static int64_t CeilDiv(int64_t a, int64_t b)
    {
        return (a + b - 1) / b;
    }

    __aicore__ inline static int64_t AlignUp(int64_t v, int64_t unit)
    {
        return (v + unit - 1) / unit * unit;
    }

    __aicore__ inline static int64_t Min64(int64_t a, int64_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ inline static int64_t Max64(int64_t a, int64_t b)
    {
        return a > b ? a : b;
    }

    __aicore__ inline int32_t CuVal(int64_t idx) const
    {
        return FgdRdI32(cuPtr_, idx);
    }

    __aicore__ inline int64_t SeqLen(int64_t s) const
    {
        return static_cast<int64_t>(CuVal(s + 1)) - static_cast<int64_t>(CuVal(s));
    }

    // The ring buffer holds the conv window preceding the token currently being
    // computed: after token t is processed it holds full rows [t+1, t+hist_].
    // Full row r lives at slot r % hist_.
    __aicore__ inline int64_t RingSlotOff(int64_t fullRow) const
    {
        const int64_t slot = hist_ > 0 ? fullRow % hist_ : 0;
        return slot * chanAlign_;
    }

    // One contiguous GM->UB copy of `count` dtype elements. Lanes beyond
    // `count` keep stale UB data; every consumer masks its stores by the real
    // element count, so the tail never reaches memory.
    __aicore__ inline void CopyRowIn(
        LocalTensor<T> dst, const GlobalTensor<T> &gm, int64_t offset, int64_t count) const
    {
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        // Large rightPadding values in DataCopyPadExtParams fault the vector
        // core on this target; load without padding.
        DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
        DataCopyPad(dst, gm[offset], params, pad);
    }

    // Copies `count` elements starting at slot[sliceOff] to GM. DataCopyPad on
    // this target permits an unaligned GM destination but requires the UB
    // source to start on a 32-byte boundary. Slices such as slot[keyDim] (K)
    // or slot[2*keyDim] (V) sit at arbitrary byte offsets when key_dim /
    // value_dim are not multiples of 16 (FP16/BF16) or 8 (FP32); those are
    // repacked element-by-element into an aligned scratch slot first. The
    // scratch is an xQue_ slot taken via AllocTensor/FreeTensor (the same
    // no-EnQue hold pattern WriteBackCache uses on wQue_): both slots are free
    // here because the conv input loop has drained and CopyOutRow runs between
    // token rows. Reusing an existing allocation keeps every InitBuffer size
    // identical to the v13 layout — on this target TPipe regions can overlap,
    // so changing an allocation size re-arranges aliasing and corrupted
    // unrelated paths (observed: conv_cache_out) — and it avoids a separate
    // TBuf, whose region overlapped output staging on this target. The scalar
    // round-trip is bit-preserving (T -> T), and the repack only runs for
    // actually misaligned views, so aligned (official-perf) shapes keep the
    // direct DMA path.
    __aicore__ inline void CopyOutRow(
        const GlobalTensor<T> &gm, int64_t offset, LocalTensor<T> slot,
        int64_t sliceOff, int64_t count)
    {
        if (count <= 0) {
            return;
        }
        LocalTensor<T> src = slot[sliceOff];
        const uintptr_t addr = reinterpret_cast<uintptr_t>(src.GetPhyAddr());
        if (addr % kUbAlignBytes != 0) {
            // Vector-pipe writes to the slot (the 16-bit Cast chain) must
            // complete before the scalar repack reads the slice.
            PipeBarrier<PIPE_ALL>();
            LocalTensor<T> tmp = xQue_.template AllocTensor<T>();
            for (int64_t i = 0; i < count; ++i) {
                tmp.SetValue(i, src.GetValue(i));
            }
            // Scalar UB stores must complete before the MTE3 DMA reads them.
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(gm[offset], tmp, params);
            // VECIN recycling only orders its normal vector consumer. This
            // borrowed slot was read by MTE3; finish that DMA before reuse.
            FgdHandoff<HardEvent::MTE3_MTE2>();
            xQue_.FreeTensor(tmp);
            return;
        }
        DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(gm[offset], src, params);
    }

    __aicore__ inline void ResolveConvItem(int64_t item)
    {
        int64_t remaining = item;
        for (int64_t s = 0; s < numSeqs_; ++s) {
            const int64_t len = SeqLen(s);
            if (len <= 0) {
                continue;
            }
            const int64_t count = CeilDiv(len, segLen_) * blocksPerSeq_;
            if (remaining < count) {
                seq_ = s;
                seg_ = remaining / blocksPerSeq_;
                blk_ = remaining % blocksPerSeq_;
                return;
            }
            remaining -= count;
        }
        // Unreachable for item < numConvItems.
        seq_ = 0;
        seg_ = 0;
        blk_ = 0;
    }

    // Stages the kernel_size conv weight rows of this channel block (bf16).
    // The caller keeps the tensor until the token loop is done.
    __aicore__ inline LocalTensor<T> LoadWeights(int64_t c0)
    {
        LocalTensor<T> wRaw = wQue_.AllocTensor<T>();
        if(chan_==chanAlign_){
            DataCopyExtParams par{static_cast<uint16_t>(kernelSize_),static_cast<uint32_t>(chan_*sizeof(T)),static_cast<uint32_t>((convDim_-chan_)*sizeof(T)),0,0};
            DataCopyPadExtParams<T> pad{false,0,0,static_cast<T>(0)};
            DataCopyPad(wRaw,wGm_[c0],par,pad);
        }else
        for (int64_t k = 0; k < kernelSize_; ++k) {
            CopyRowIn(wRaw[k * chanAlign_], wGm_, k * convDim_ + c0, chan_);
        }
        wQue_.EnQue(wRaw);
        return wQue_.DeQue<T>();
    }

    // Copies the hist prefix rows of seq s (cache slot ri[s]) into the fp32
    // workspace snapshot, layout [seq][row][conv_dim]. Only called for
    // multi-segment sequences before the SyncAll barrier.
    __aicore__ inline void SnapshotPrefix(int64_t s)
    {
        const int32_t ri = FgdRdI32(riPtr_, s);
        const int64_t base = static_cast<int64_t>(ri) * cacheHist_ * cacheStride_ + colOff_;
        for (int64_t r = 0; r < hist_; ++r) {
            int64_t done = 0;
            while (done < convDim_) {
                const int64_t chunk = Min64(convDim_ - done, kSnapChunk);
                LocalTensor<T> raw = snapQue_.AllocTensor<T>();
                DataCopyExtParams in{1, static_cast<uint32_t>(chunk * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
                DataCopyPad(raw, cacheGm_[base + r * cacheStride_ + done], in, pad);
                snapQue_.EnQue(raw);
                raw = snapQue_.DeQue<T>();
                LocalTensor<float> f32 = snapF32Que_.AllocTensor<float>();
                VWiden<T>(f32, raw, chunk);
                snapQue_.FreeTensor(raw);
                snapF32Que_.EnQue(f32);
                f32 = snapF32Que_.DeQue<float>();
                DataCopyExtParams out{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
                    DataCopyPad(snapGm_[(s * hist_ + r) * convDim_ + done], f32, out);
                snapF32Que_.FreeTensor(f32);
                done += chunk;
            }
        }
    }

    // Fills the ring buffer with the hist_ rows preceding segment-local token 0
    // (global token t0). Prefix rows are the last hist_ rows of the previous
    // context; they come from qkv rows of earlier segments, from the cache slot
    // (first segment with initial state), or are zero (cold start).
    __aicore__ inline void InitRing(int64_t seq, int64_t s0, int64_t t0, int32_t ri, bool useCache, bool useSnap,
        int64_t c0)
    {
        if (hist_ <= 0) {
            return;
        }
        if (t0 > 0) {
            LocalTensor<T> raw = wQue_.AllocTensor<T>();
            for (int64_t r = 0; r < hist_; ++r) {
                CopyRowIn(raw[r * chanAlign_], qkvGm_, (s0 + t0 - hist_ + r) * convDim_ + c0, chan_);
            }
            wQue_.EnQue(raw);
            raw = wQue_.DeQue<T>();
            for (int64_t r = 0; r < hist_; ++r) {
                // qkv row (s0 + t0 - hist_ + r) corresponds to full row
                // t0 - hist_ + r whose full index is hist_ + (t0 - hist_ + r).
                VWiden<T>(ringUb_[RingSlotOff(t0 + r)], raw[r * chanAlign_], chanAlign_);
            }
            wQue_.FreeTensor(raw);
        } else if (useCache && useSnap) {
            // Prefix was snapshotted to fp32 workspace before any writeback.
            for (int64_t r = 0; r < hist_; ++r) {
                DataCopyExtParams in{1, static_cast<uint32_t>(chan_ * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
                LocalTensor<float> slot = ringUb_[RingSlotOff(r)];
                DataCopyPad(slot, snapGm_[(seq * hist_ + r) * convDim_ + c0], in, pad);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else if (useCache) {
            const int64_t base = static_cast<int64_t>(ri) * cacheHist_ * cacheStride_ + colOff_ + c0;
            LocalTensor<T> raw = wQue_.AllocTensor<T>();
            for (int64_t r = 0; r < hist_; ++r) {
                CopyRowIn(raw[r * chanAlign_], cacheGm_, base + r * cacheStride_, chan_);
            }
            wQue_.EnQue(raw);
            raw = wQue_.DeQue<T>();
            for (int64_t r = 0; r < hist_; ++r) {
                VWiden<T>(ringUb_[RingSlotOff(r)], raw[r * chanAlign_], chanAlign_);
            }
            wQue_.FreeTensor(raw);
        } else {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
            Duplicate(ringUb_, 0.0f, static_cast<uint32_t>(hist_ * chanAlign_));
#endif
        }
    }

    // 8 rows x 64 lanes. Four adjacent windows share the same widened rows;
    // each tap broadcasts a single 64-float weight row over repeatCount rows.
    __aicore__ inline void Rect(int64_t s0,int64_t t,int64_t c0,int64_t nr,LocalTensor<T> weights) {
        auto raw=tileRaw_.template Get<T>(); auto f=tileF_.template Get<float>();
        auto acc=tileA_.template Get<float>(); auto tmp=tileT_.template Get<float>();
        auto dst=tileOut_.template Get<T>(); auto wf=tileW_.template Get<float>();
        const int64_t rows=nr+hist_; const uint32_t ne=nr*64;
        for(int64_t cc=0;cc<chan_;cc+=64){
            const int64_t col=c0+cc; const int64_t prefix=Max64(0,hist_-t);
            if(prefix && !useCacheCur_) Duplicate(f,0.f,static_cast<uint32_t>(prefix*64));
            DataCopyPadExtParams<T> pad{false,0,0,static_cast<T>(0)};
            if(prefix && useCacheCur_){DataCopyExtParams p{static_cast<uint16_t>(prefix),static_cast<uint32_t>(64*sizeof(T)),static_cast<uint32_t>((cacheStride_-64)*sizeof(T)),0,0}; DataCopyPad(raw,cacheGm_[riBaseCur_+t*cacheStride_+colOff_+col],p,pad);}
            DataCopyExtParams q{static_cast<uint16_t>(rows-prefix),static_cast<uint32_t>(64*sizeof(T)),static_cast<uint32_t>((convDim_-64)*sizeof(T)),0,0};
            DataCopyPad(raw[prefix*64],qkvGm_[(s0+t-hist_+prefix)*convDim_+col],q,pad); PipeBarrier<PIPE_ALL>();
            const int64_t skip=useCacheCur_?0:prefix;
            Cast(f[skip*64],raw[skip*64],RoundMode::CAST_NONE,static_cast<uint32_t>((rows-skip)*64));
            for(int64_t k=0;k<kernelSize_;++k) Cast(wf[k*64],weights[k*chanAlign_+cc],RoundMode::CAST_NONE,64);
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams rep{1,1,1,8,8,0};
            Mul(acc,f,wf,64,static_cast<uint8_t>(nr),rep);
            if (kernelSize_ == 1) PipeBarrier<PIPE_V>();
            for(int64_t k=1;k<kernelSize_;++k){Mul(tmp,f[k*64],wf[k*64],64,static_cast<uint8_t>(nr),rep);PipeBarrier<PIPE_V>();Add(acc,acc,tmp,ne);PipeBarrier<PIPE_V>();}
            Muls(tmp,acc,-1.f,ne);PipeBarrier<PIPE_V>();Exp(tmp,tmp,ne);PipeBarrier<PIPE_V>();Adds(tmp,tmp,1.f,ne);PipeBarrier<PIPE_V>();Div(acc,acc,tmp,ne);PipeBarrier<PIPE_V>();Cast(dst,acc,RoundMode::CAST_RINT,ne);PipeBarrier<PIPE_ALL>();
            const int64_t dim=col<2*keyDim_?keyDim_:valueDim_;
            DataCopyExtParams o{static_cast<uint16_t>(nr),static_cast<uint32_t>(64*sizeof(T)),0,static_cast<uint32_t>((dim-64)*sizeof(T)),0};
            if(col<keyDim_) DataCopyPad(qOutGm_[(s0+t)*dim+col],dst,o);
            else if(col<2*keyDim_) DataCopyPad(kOutGm_[(s0+t)*dim+col-keyDim_],dst,o);
            else DataCopyPad(vOutGm_[(s0+t)*dim+col-2*keyDim_],dst,o);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ShortRect(int64_t s0,int64_t t,int64_t c0,int64_t nr,int32_t wi,LocalTensor<T> weights) {
        auto raw=tileRaw_.template Get<T>(); auto f=tileF_.template Get<float>();
        auto acc=tileA_.template Get<float>(); auto tmp=tileT_.template Get<float>();
        auto dst=tileOut_.template Get<T>(); auto wf=tileW_.template Get<float>();
        const int64_t rows=nr+hist_; const uint32_t ne=nr*chan_;
        for(int64_t cc=0;cc<chan_;cc+=chan_){
            const int64_t col=c0+cc; const int64_t prefix=Max64(0,hist_-t);
            if(prefix && !useCacheCur_) Duplicate(raw.template ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),static_cast<uint32_t>(prefix*chan_));
            DataCopyPadExtParams<T> pad{false,0,0,static_cast<T>(0)};
            if(prefix && useCacheCur_){DataCopyExtParams p{static_cast<uint16_t>(prefix),static_cast<uint32_t>(chan_*sizeof(T)),static_cast<uint32_t>((cacheStride_-chan_)*sizeof(T)),0,0}; DataCopyPad(raw,cacheGm_[riBaseCur_+t*cacheStride_+colOff_+col],p,pad);}
            DataCopyExtParams q{static_cast<uint16_t>(rows-prefix),static_cast<uint32_t>(chan_*sizeof(T)),static_cast<uint32_t>((convDim_-chan_)*sizeof(T)),0,0};
            DataCopyPad(raw[prefix*chan_],qkvGm_[(s0+t-hist_+prefix)*convDim_+col],q,pad); PipeBarrier<PIPE_ALL>();
            if(wi>=0){
                const auto base=static_cast<int64_t>(wi)*cacheHist_*cacheStride_+colOff_+col;
                DataCopyExtParams cp{static_cast<uint16_t>(hist_),static_cast<uint32_t>(chan_*sizeof(T)),0,static_cast<uint32_t>((cacheStride_-chan_)*sizeof(T)),0};
                if(hist_) DataCopyPad(cacheOutGm_[base],raw[nr*chan_],cp);
                if(cacheHist_>hist_){auto zero=raw[rows*chan_];Duplicate(zero.template ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),static_cast<uint32_t>(chan_));PipeBarrier<PIPE_ALL>();cp.blockCount=1;for(int64_t r=hist_;r<cacheHist_;++r)DataCopyPad(cacheOutGm_[base+r*cacheStride_],zero,cp);}
            }
            const int64_t skip=0;
            Cast(f[skip*chan_],raw[skip*chan_],RoundMode::CAST_NONE,static_cast<uint32_t>((rows-skip)*chan_));
            Cast(wf,weights,RoundMode::CAST_NONE,static_cast<uint32_t>(kernelSize_*chan_));
            PipeBarrier<PIPE_V>();
            BinaryRepeatParams rep{1,1,1,static_cast<uint8_t>(chan_/8),static_cast<uint8_t>(chan_/8),0};
            for(int h=0;h<chan_;h+=64) Mul(acc[h],f[h],wf[h],64,static_cast<uint8_t>(nr),rep);
            for(int64_t k=1;k<kernelSize_;++k){for(int h=0;h<chan_;h+=64) Mul(tmp[h],f[k*chan_+h],wf[k*chan_+h],64,static_cast<uint8_t>(nr),rep);PipeBarrier<PIPE_V>();Add(acc,acc,tmp,ne);PipeBarrier<PIPE_V>();}
            Muls(tmp,acc,-1.f,ne);PipeBarrier<PIPE_V>();Exp(tmp,tmp,ne);PipeBarrier<PIPE_V>();Adds(tmp,tmp,1.f,ne);PipeBarrier<PIPE_V>();Div(acc,acc,tmp,ne);PipeBarrier<PIPE_V>();Cast(dst,acc,RoundMode::CAST_RINT,ne);PipeBarrier<PIPE_ALL>();
            const int64_t dim=col<2*keyDim_?keyDim_:valueDim_;
            DataCopyExtParams o{static_cast<uint16_t>(nr),static_cast<uint32_t>(chan_*sizeof(T)),0,static_cast<uint32_t>((dim-chan_)*sizeof(T)),0};
            if(col<keyDim_) DataCopyPad(qOutGm_[(s0+t)*dim+col],dst,o);
            else if(col<2*keyDim_) DataCopyPad(kOutGm_[(s0+t)*dim+col-keyDim_],dst,o);
            else DataCopyPad(vOutGm_[(s0+t)*dim+col-2*keyDim_],dst,o);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void ProcessConvItem()
    {
        const int64_t s0 = CuVal(seq_);
        const int64_t len = SeqLen(seq_);
        const int64_t t0 = seg_ * segLen_;
        const int64_t t1 = Min64(len, t0 + segLen_);
        const int64_t c0 = blk_ * chanBlock_;
        chan_ = Min64(convDim_ - c0, chanBlock_);
        const int32_t ri = FgdRdI32(riPtr_, seq_);
        const int32_t wi = FgdRdI32(wiPtr_, seq_);
        // All conv I/O goes through the proven-reliable synchronous scalar u16
        // GM reads; the asynchronous MTE2 staging path is unusable here.
        useCacheCur_ = FgdRdU8(iniPtr_, seq_) != 0 && ri >= 0;
        riBaseCur_ = static_cast<int64_t>(ri) * cacheHist_ * cacheStride_;

        // Long rows use a small token×channel tile.  The weight rows are
        // staged once and reused across the tile (instead of reloading them
        // for every token); tails still use the exact v2 scalar path.
        const bool longTile = (sizeof(T) == 2 && len >= 1 && (len > 4 || kernelSize_ != 1) && chan_%64==0 && keyDim_%64==0 && valueDim_%64==0 && kernelSize_<=8);
        if (longTile) {
            activeWeights_ = LoadWeights(c0);
            activeWeightsValid_ = true;
            for (int64_t tb = t0; tb < t1; tb += kLongTokenTile) {
                const int64_t te = Min64(t1, tb + kLongTokenTile);
                if constexpr(sizeof(T)==2) { if(len<=4 && chan_==chanBlock_ && chan_%128==0 && keyDim_%chan_==0 && valueDim_%chan_==0) ShortRect(s0,tb,c0,te-tb,wi,activeWeights_); else Rect(s0,tb,c0,te-tb,activeWeights_); }
            }
            activeWeightsValid_ = false;
            wQue_.FreeTensor(activeWeights_);
        } else {
            for (int64_t t = t0; t < t1; ++t) ComputeToken(s0, t, c0);
        }

        if (t1 == len && wi >= 0 && !(longTile && len<=4 && chan_==chanBlock_ && chan_%128==0 && keyDim_%chan_==0 && valueDim_%chan_==0)) {
            WriteBackCache(wi, len, c0);
        }
    }

    // Computes the output row of global token t: window taps come straight
    // from qkv/cache GM via synchronous u16 scalar reads (window = full rows
    // [t, t+hist_-1] plus the current row), SiLU in scalar fp32, and the
    // q/k/v slices are written with SetValue then copied out via MTE3.
    __aicore__ inline void ComputeToken(int64_t s0, int64_t t, int64_t c0)
    {
        const T td{};
        const __gm__ uint16_t *qkvU = reinterpret_cast<const __gm__ uint16_t *>(qkvGm_.GetPhyAddr());
        const __gm__ uint16_t *wU = reinterpret_cast<const __gm__ uint16_t *>(wGm_.GetPhyAddr());
        const __gm__ uint16_t *cacheU = reinterpret_cast<const __gm__ uint16_t *>(cacheGm_.GetPhyAddr());
        const int64_t row = s0 + t;
        const int64_t hst = hist_;
        const int64_t ks = kernelSize_;
        LocalTensor<T> outSt = outQue_.AllocTensor<T>();
        if constexpr (sizeof(T) == 2) {
            LocalTensor<T> weights = activeWeightsValid_ ? activeWeights_ : LoadWeights(c0);
            const bool ownWeights = !activeWeightsValid_;
            for (int64_t start = 0; start < chan_; start += 64) {
                const uint32_t n = static_cast<uint32_t>(Min64(chan_-start,64));
                Duplicate(cvAccUb_,0.f,n);
                for (int64_t j=0;j<ks;++j) {
                    const int64_t fr=t-hst+j;
                    if (fr<0 && !useCacheCur_) continue;
                    auto raw=xQue_.template AllocTensor<T>();
                    if (fr>=0) CopyRowIn(raw,qkvGm_,(s0+fr)*convDim_+c0+start,n);
                    else CopyRowIn(raw,cacheGm_,riBaseCur_+(fr+hst)*cacheStride_+colOff_+c0+start,n);
                    xQue_.EnQue(raw); raw=xQue_.template DeQue<T>();
                    Cast(cvXUb_,raw,RoundMode::CAST_NONE,n);
                    Cast(cvWUb_,weights[j*chanAlign_+start],RoundMode::CAST_NONE,n);
                    PipeBarrier<PIPE_V>(); Mul(cvTnUb_,cvXUb_,cvWUb_,n); PipeBarrier<PIPE_V>();
                    Add(cvAccUb_,cvAccUb_,cvTnUb_,n); PipeBarrier<PIPE_V>(); xQue_.FreeTensor(raw);
                }
                Muls(cvTnUb_,cvAccUb_,-1.f,n); PipeBarrier<PIPE_V>(); Exp(cvTnUb_,cvTnUb_,n); PipeBarrier<PIPE_V>();
                Adds(cvTnUb_,cvTnUb_,1.f,n); PipeBarrier<PIPE_V>(); Div(cvXUb_,cvAccUb_,cvTnUb_,n); PipeBarrier<PIPE_V>();
                Cast(outSt[start],cvXUb_,RoundMode::CAST_RINT,n); PipeBarrier<PIPE_V>();
            }
            if (ownWeights) wQue_.FreeTensor(weights);
        } else {
        FgdHandoff<HardEvent::MTE3_S>();
        for (int64_t c = 0; c < chan_; ++c) {
            const int64_t col = c0 + c;
            float acc = FgdLoadF(qkvU, (row * convDim_ + col), td) *
                        FgdLoadF(wU, ((ks - 1) * convDim_ + col), td);
            for (int64_t jj = 0; jj < hst; ++jj) {
                const int64_t fr = t - hst + jj;
                float xv = 0.0f;
                if (fr >= 0) {
                    xv = FgdLoadF(qkvU, ((s0 + fr) * convDim_ + col), td);
                } else if (useCacheCur_) {
                    xv = FgdLoadF(cacheU, (riBaseCur_ + (fr + hst) * cacheStride_ + colOff_ + col), td);
                }
                acc += xv * FgdLoadF(wU, (jj * convDim_ + col), td);
            }
            // Stable SiLU: see FgdSilu. The naive 1/(1+exp(-acc)) form breaks
            // for |acc| > 88, where the scalar exponent bit-field wraps.
            FgdStoreF(outSt, c, FgdSilu(acc), td);
        }
        FgdHandoff<HardEvent::S_MTE3>();
        }
        outQue_.EnQue(outSt);
        outSt = outQue_.DeQue<T>();

        const int64_t lo = c0;
        const int64_t hi = c0 + chan_;
        if (lo < keyDim_) {
            CopyOutRow(qOutGm_, row * keyDim_ + lo, outSt, 0, Min64(hi, keyDim_) - lo);
        }
        const int64_t kStart = keyDim_;
        const int64_t kEnd = 2 * keyDim_;
        if (hi > kStart && lo < kEnd) {
            const int64_t k2 = Max64(lo, kStart);
            CopyOutRow(kOutGm_, row * keyDim_ + (k2 - kStart), outSt, k2 - lo, Min64(hi, kEnd) - k2);
        }
        if (hi > kEnd) {
            const int64_t v2 = Max64(lo, kEnd);
            CopyOutRow(vOutGm_, row * valueDim_ + (v2 - kEnd), outSt, v2 - lo, hi - v2);
        }
        outQue_.FreeTensor(outSt);
    }

    // Called by the last segment of a sequence only: writes the trailing
    // cache_hist rows (an exact raw copy of the conv window tail, read
    // directly from qkv/cache GM with scalar u16 loads) and zeroes spare rows
    // [kernel_size - 1, cache_hist) within this block's columns.
    __aicore__ inline void WriteBackCache(int32_t wi, int64_t len, int64_t c0)
    {
        const int64_t base=static_cast<int64_t>(wi)*cacheHist_*cacheStride_+colOff_+c0;
        const int64_t s0=CuVal(seq_);
        // Reuse the weight input queue after the token loop. All old rows for
        // this channel block are staged before any possibly aliasing GM write.
        auto buf=wQue_.template AllocTensor<T>();
        for(int64_t r=0;r<hist_;++r){
            auto slot=buf[r*chanAlign_]; const int64_t fr=len+r-hist_;
            if(fr>=0) CopyRowIn(slot,qkvGm_,(s0+fr)*convDim_+c0,chan_);
            else if(useCacheCur_) CopyRowIn(slot,cacheGm_,riBaseCur_+(len+r)*cacheStride_+colOff_+c0,chan_);
            else Duplicate(slot.template ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),static_cast<uint32_t>(chanAlign_*sizeof(T)/2));
        }
        auto zero=buf[hist_*chanAlign_];
        if(cacheHist_>hist_) Duplicate(zero.template ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),static_cast<uint32_t>(chanAlign_*sizeof(T)/2));
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams par{1,static_cast<uint32_t>(chan_*sizeof(T)),0,0,0};
        for(int64_t r=0;r<cacheHist_;++r) DataCopyPad(cacheOutGm_[base+r*cacheStride_],buf[Min64(r,hist_)*chanAlign_],par);
        PipeBarrier<PIPE_ALL>(); wQue_.FreeTensor(buf);

    }

    __aicore__ inline void ProcessGateBlock(int64_t gb)
    {
        const int64_t g0 = gb * gateRows_;
        const int64_t g1 = Min64(numTokens_, g0 + gateRows_);
        const int64_t rows = g1 - g0;
        if (rows <= 0) {
            return;
        }
        const int64_t elems = rows * hv_;

        // compute_gate=false matches the reference: g_out and beta_out are zeros.
        if (!computeGate_) {
            LocalTensor<T> gSt = gStQue_.AllocTensor<T>();
            Duplicate(gSt, static_cast<T>(0), gateCap_);
            gStQue_.EnQue(gSt);
            gSt = gStQue_.DeQue<T>();
            CopyOutRow(gOutGm_, g0 * hv_, gSt, 0, elems);
            gStQue_.FreeTensor(gSt);
            LocalTensor<T> bSt = bStQue_.AllocTensor<T>();
            Duplicate(bSt, static_cast<T>(0), gateCap_);
            bStQue_.EnQue(bSt);
            bSt = bStQue_.DeQue<T>();
            CopyOutRow(betaOutGm_, g0 * hv_, bSt, 0, elems);
            bStQue_.FreeTensor(bSt);
            return;
        }

        // Operate on one contiguous rectangle when rows start on UB blocks;
        // odd widths use separate aligned scratch rows instead of unaligned UB views.
        const bool packed=(hv_%8)==0;
        const uint32_t width=static_cast<uint32_t>(hv_);
        DataCopyExtParams par{1,static_cast<uint32_t>(width*4),0,0,0};
        DataCopyPadExtParams<float> noPad{false,0,0,0.f};
        DataCopyPad(aLogUb_,aLogGm_,par,noPad);DataCopyPad(dtBiasUb_,dtBiasGm_,par,noPad);PipeBarrier<PIPE_ALL>();
        if(packed){for(int64_t filled=hv_;filled<elems;filled*=2){const uint32_t m=Min64(filled,elems-filled);Adds(aLogUb_[filled],aLogUb_,0.f,m);Adds(dtBiasUb_[filled],dtBiasUb_,0.f,m);PipeBarrier<PIPE_V>();}}
        for(int64_t i=0;i<rows;i+=packed?rows:1){
            const uint32_t n=packed?elems:width; const int64_t off=(g0+i)*hv_;
            auto av=gaQue_.template AllocTensor<T>(); auto bv=gbQue_.template AllocTensor<T>();CopyRowIn(av,aGm_,off,n);CopyRowIn(bv,bGm_,off,n);gaQue_.EnQue(av);gbQue_.EnQue(bv);av=gaQue_.template DeQue<T>();bv=gbQue_.template DeQue<T>();
            if constexpr(sizeof(T)==2){Cast(fAUb_,av,RoundMode::CAST_NONE,n);Cast(fBUb_,bv,RoundMode::CAST_NONE,n);}else{Adds(fAUb_,av,0.f,n);Adds(fBUb_,bv,0.f,n);}PipeBarrier<PIPE_V>();
            Add(fAUb_,fAUb_,dtBiasUb_,n);Muls(fBUb_,fBUb_,-1.f,n);PipeBarrier<PIPE_V>();
            Exp(fBUb_, fBUb_, n);
            PipeBarrier<PIPE_V>();
            Adds(fBUb_, fBUb_, 1.f, n);
            Duplicate(fTUb_, 1.f, n);
            PipeBarrier<PIPE_V>();
            Div(fBUb_, fTUb_, fBUb_, n);
            PipeBarrier<PIPE_V>();
            auto bsEarly = bStQue_.template AllocTensor<T>();
            if constexpr (sizeof(T) == 2) Cast(bsEarly,fBUb_,RoundMode::CAST_RINT,n);
            else Adds(bsEarly,fBUb_,0.f,n);
            PipeBarrier<PIPE_V>();

            // z=max(x,-16). Below -16, log(softplus(x)) differs from x
            // by at most exp(-16)/2. Extend log(softplus(z)) linearly there
            // rather than taking a logarithm of an underflowed exponential.
            Maxs(fTUb_, fAUb_, -16.f, n);
            Maxs(fOUb_, fAUb_, 0.f, n);
            PipeBarrier<PIPE_V>();
            // z=max(x,-16); min(x,0)-min(z,0) restores the negative tail.
            Abs(fTUb_, fTUb_, n);
            PipeBarrier<PIPE_V>();
            Muls(fTUb_, fTUb_, -1.f, n);
            PipeBarrier<PIPE_V>();
            Exp(fTUb_, fTUb_, n);
            PipeBarrier<PIPE_V>();
            Adds(fBUb_, fTUb_, 1.f, n);
            PipeBarrier<PIPE_V>();
            // log1p-compensated softplus core: Ln(fl(1+u)) drops u's low
            // bits once u < 2^-24; recover the exact add residual via the
            // Sterbenz-safe subtract and add it back, so the deep-negative
            // tail keeps full precision without a second logarithm.
            Adds(fAUb_, fBUb_, -1.f, n);
            PipeBarrier<PIPE_V>();
            Sub(fTUb_, fTUb_, fAUb_, n);
            Ln(fBUb_, fBUb_, n);
            PipeBarrier<PIPE_V>();
            Add(fBUb_, fBUb_, fTUb_, n);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(T) == 2) Cast(fAUb_,av,RoundMode::CAST_NONE,n);
            else Adds(fAUb_,av,0.f,n);
            PipeBarrier<PIPE_V>();
            Add(fOUb_, fOUb_, fBUb_, n);
            Add(fAUb_, fAUb_, dtBiasUb_, n);
            PipeBarrier<PIPE_V>();
            Ln(fOUb_, fOUb_, n);
            Adds(fAUb_, fAUb_, 16.f, n);
            PipeBarrier<PIPE_V>();
            Mins(fAUb_, fAUb_, 0.f, n);
            PipeBarrier<PIPE_V>();
            Add(fOUb_, fOUb_, fAUb_, n);
            PipeBarrier<PIPE_V>();
            if constexpr (sizeof(T) == 4) {
                // FP32 path: exp(a_log + log(softplus)) loses the low bits of
                // log(softplus) when the sum rounds at magnitude ~87 (half-ULP
                // 3.8e-6 -> ~53 ULP after exp).  Compensated TwoSum: keep the
                // exact add residual e and scale exp(t) by (1+e).  This stays
                // branch-free and preserves the correct overflow/underflow of
                // exp(t) itself (Inf/0 semantics match the reference).
                Adds(fBUb_, fOUb_, 0.f, n);            // b = log(softplus)
                PipeBarrier<PIPE_V>();
                Add(fTUb_, fBUb_, aLogUb_, n);         // t = fl(a + b)
                PipeBarrier<PIPE_V>();
                Sub(fAUb_, fTUb_, aLogUb_, n);         // d = t - a (exact)
                PipeBarrier<PIPE_V>();
                Sub(fOUb_, fTUb_, fAUb_, n);           // t' = t - d
                PipeBarrier<PIPE_V>();
                Sub(fOUb_, aLogUb_, fOUb_, n);         // a - t'
                PipeBarrier<PIPE_V>();
                Sub(fBUb_, fBUb_, fAUb_, n);           // b - d
                PipeBarrier<PIPE_V>();
                Add(fAUb_, fOUb_, fBUb_, n);           // e = (a-t') + (b-d)
                PipeBarrier<PIPE_V>();
                Adds(fAUb_, fAUb_, 1.f, n);            // w = 1 + e
                PipeBarrier<PIPE_V>();
                Exp(fTUb_, fTUb_, n);                  // y = exp(t)
                PipeBarrier<PIPE_V>();
                Mul(fOUb_, fTUb_, fAUb_, n);           // y * w
            } else {
                Add(fOUb_, fOUb_, aLogUb_, n);
                PipeBarrier<PIPE_V>();
                Exp(fOUb_, fOUb_, n);
            }
            PipeBarrier<PIPE_V>();
            Muls(fOUb_, fOUb_, -1.f, n);
            PipeBarrier<PIPE_V>();
            auto gs = gStQue_.template AllocTensor<T>();
            if constexpr(sizeof(T)==2){Cast(gs,fOUb_,RoundMode::CAST_RINT,n);}else{Adds(gs,fOUb_,0.f,n);}PipeBarrier<PIPE_ALL>();CopyOutRow(gOutGm_,off,gs,0,n);CopyOutRow(betaOutGm_,off,bsEarly,0,n);PipeBarrier<PIPE_ALL>();gStQue_.FreeTensor(gs);bStQue_.FreeTensor(bsEarly);gaQue_.FreeTensor(av);gbQue_.FreeTensor(bv);
        }

    }

private:
    TBuf<QuePosition::VECCALC> tileRaw_,tileF_,tileA_,tileT_,tileOut_,tileW_;
    TPipe pipe_;

    GlobalTensor<T> qkvGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<T> cacheGm_;
    // Scalar index tensors are read via raw GM pointer dereference: in the
    // AIV-only build the GlobalTensor.GetValue scalar path faults with
    // "scalar instruction accesses an invalid GM address" on this target,
    // while plain __gm__ dereference (same as the tiling reads) is fine.
    __gm__ const int32_t *cuPtr_{nullptr};
    __gm__ const int32_t *riPtr_{nullptr};
    __gm__ const int32_t *wiPtr_{nullptr};
    __gm__ const uint8_t *iniPtr_{nullptr};
    int64_t needsSync_{0};
    GlobalTensor<T> aGm_;
    GlobalTensor<T> bGm_;
    GlobalTensor<float> aLogGm_;
    GlobalTensor<float> dtBiasGm_;
    GlobalTensor<T> qOutGm_;
    GlobalTensor<T> kOutGm_;
    GlobalTensor<T> vOutGm_;
    GlobalTensor<T> gOutGm_;
    GlobalTensor<T> betaOutGm_;
    GlobalTensor<T> cacheOutGm_;

    TQue<QuePosition::VECIN, 2> xQue_;
    TQue<QuePosition::VECIN, 1> wQue_;
    TQue<QuePosition::VECOUT, 2> outQue_;
    TQue<QuePosition::VECOUT, 2> cacheQue_;
    TBuf<QuePosition::VECCALC> ringBuf_;

    TQue<QuePosition::VECIN, 2> gaQue_;
    TQue<QuePosition::VECIN, 1> gbQue_;
    TQue<QuePosition::VECIN, 2> paramQue_;
    TBuf<QuePosition::VECCALC> aLogBuf_;
    TBuf<QuePosition::VECCALC> dtBiasBuf_;

    const __gm__ uint16_t *aU16_{nullptr};
    const __gm__ uint16_t *bU16_{nullptr};
    const __gm__ uint16_t *aLogU16_{nullptr};
    const __gm__ uint16_t *dtBiasU16_{nullptr};
    TBuf<QuePosition::VECCALC> fABuf_;
    TBuf<QuePosition::VECCALC> fBBuf_;
    TBuf<QuePosition::VECCALC> fTBuf_;
    TBuf<QuePosition::VECCALC> fOBuf_;
    TBuf<QuePosition::VECCALC> cvXBuf_;
    TBuf<QuePosition::VECCALC> cvWBuf_;
    TBuf<QuePosition::VECCALC> cvAccBuf_;
    TBuf<QuePosition::VECCALC> cvTnBuf_;
    TQue<QuePosition::VECOUT, 1> gStQue_;
    TQue<QuePosition::VECOUT, 1> bStQue_;
    TQue<QuePosition::VECIN, 1> snapQue_;
    TQue<QuePosition::VECOUT, 1> snapF32Que_;

    LocalTensor<float> ringUb_;
    LocalTensor<float> aLogUb_;
    LocalTensor<float> dtBiasUb_;
    LocalTensor<float> fAUb_;
    LocalTensor<float> fBUb_;
    LocalTensor<float> fTUb_;
    LocalTensor<float> fOUb_;
    LocalTensor<float> cvXUb_;
    LocalTensor<float> cvWUb_;
    LocalTensor<float> cvAccUb_;
    LocalTensor<float> cvTnUb_;

    GlobalTensor<float> snapGm_;

    FgdTilingData td_{};
    int64_t numTokens_{0};
    int64_t numSeqs_{0};
    int64_t convDim_{0};
    int64_t keyDim_{0};
    int64_t valueDim_{0};
    int64_t hv_{0};
    int64_t kernelSize_{0};
    int64_t cacheHist_{0};
    int64_t cacheStride_{0};
    int64_t colOff_{0};
    int64_t chanBlock_{0};
    int64_t blocksPerSeq_{0};
    int64_t segLen_{0};
    int64_t gateRows_{0};
    bool computeGate_{true};
    int64_t sysWsSize_{0};
    int64_t hist_{0};
    int64_t chan_{0};
    int64_t chanAlign_{0};
    int64_t gateElems_{0};
    int64_t gateCap_{0};
    int64_t hvCap_{0};
    int64_t coreNum_{1};
    int64_t blockIdx_{0};

    // Current conv work item (resolved from the flat item id).
    int64_t seq_{0};
    int64_t seg_{0};
    int64_t blk_{0};
    bool useCacheCur_{false};
    int64_t riBaseCur_{0};
    // Reused weight tile for long-sequence execution.  Ownership remains with
    // wQue_ until the tile completes, preventing aliasing with cache writeback.
    LocalTensor<T> activeWeights_;
    bool activeWeightsValid_{false};
};

template <typename T>
__aicore__ inline void RunFusedGdnConvQkvGate(GM_ADDR qkv, GM_ADDR convWeight, GM_ADDR convCache, GM_ADDR cuSeqlens,
    GM_ADDR convReadIndices, GM_ADDR convWriteIndices, GM_ADDR initialState, GM_ADDR a, GM_ADDR b, GM_ADDR aLog,
    GM_ADDR dtBias, GM_ADDR qOut, GM_ADDR kOut, GM_ADDR vOut, GM_ADDR gOut, GM_ADDR betaOut, GM_ADDR convCacheOut,
    GM_ADDR workspace, const __gm__ uint16_t *th)
{
    NsFusedGdnConvQkvGate::FusedGdnConvQkvGateOp<T> op;
    op.Init(qkv, convWeight, convCache, cuSeqlens, convReadIndices, convWriteIndices, initialState, a, b, aLog, dtBias,
        qOut, kOut, vOut, gOut, betaOut, convCacheOut, workspace, th);
    op.Process();
}

}  // namespace NsFusedGdnConvQkvGate

#endif  // __FUSED_GDN_CONV_QKV_GATE_KERNEL_H__

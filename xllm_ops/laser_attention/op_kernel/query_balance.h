/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "kernel_operator.h"

// Compact dense attention assigns 256-query groups cyclically. Estimate each
// core's cost per group from equal initial work, then redistribute whole tail
// groups without changing the per-query order of reductions.
namespace QueryBalance {
constexpr int tunedCoreCount = 24;
constexpr int maxCoreCount = 64;
constexpr int maxTransfer = 8;
constexpr int lineWords = 32;

__aicore__ inline int GroupCount(int batch, int queryHeads, int qRows)
{
    return qRows / 256 * queryHeads * batch;
}

__aicore__ inline int SampleRound(bool paired, int qRows, int kvRows, int rounds, int batch, int queryHeads)
{
    constexpr bool dynamicCores = TILING_KEY_IS(3);
    const int launchCores = get_block_num();
    const int cores = dynamicCores ? launchCores : tunedCoreCount;
    if constexpr (dynamicCores) {
        if (cores < 2 || cores > maxCoreCount) {
            return 0;
        }
    }
    const int minGroups = GroupCount(batch, queryHeads, qRows) / cores;
    const bool square = qRows == kvRows;
    if (!paired || (!dynamicCores && launchCores != tunedCoreCount) || minGroups < (square ? 8 : 32) ||
        rounds < (square ? 32 : 1024) || rounds > 16000) {
        return 0;
    }
    // Sample later when there are enough unstarted groups to transfer.
    return minGroups >= 50 ? rounds * 7 / 10 : rounds / 2;
}

__aicore__ inline __gm__ uint32_t* Mailbox(__gm__ float* sums)
{
    // Per-core scratch has two banks of eight 256x128 sections. Compact
    // dense mapping uses at most two sections per bank. Reserve up to 8 KiB
    // in the last unused section of core zero for one cache line per core.
    return reinterpret_cast<__gm__ uint32_t*>(sums) + 15 * 256 * 128;
}

__aicore__ inline void Flush(AscendC::GlobalTensor<uint32_t>& line)
{
    AscendC::DataCacheCleanAndInvalid<uint32_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(line);
}

template <typename Mapping>
__aicore__ inline void Distribute(__gm__ uint32_t* table, int rows, Mapping& mapping, int batch, int queryHeads)
{
    constexpr bool dynamicCores = TILING_KEY_IS(3);
    constexpr int capacity = dynamicCores ? maxCoreCount : tunedCoreCount;
    const int cores = dynamicCores ? get_block_num() : tunedCoreCount;
    const int groups = GroupCount(batch, queryHeads, rows);
    const int minGroups = groups / cores;
    // Each receiver can store at most maxTransfer disjoint tail ranges.
    // A donor only shortens its own contiguous range. With a large quota
    // it can give up one eighth while leaving the prefetched rounds intact
    // (late redistribution starts at about 82% of the original rounds).
    const int transferLimit = minGroups < 4 * maxTransfer ? minGroups / 4 : maxTransfer;
    const int donorLimit = minGroups / 8 > transferLimit ? minGroups / 8 : transferLimit;
    uint64_t cost[capacity];
    int assigned[capacity], quota[capacity];
    for (int i = 0; i < cores; ++i) {
        AscendC::GlobalTensor<uint32_t> line;
        line.SetGlobalBuffer(table + lineWords * i, lineWords);
        Flush(line);
        cost[i] = line.GetValue(0);
        assigned[i] = quota[i] = groups / cores + (i < groups % cores);
    }
    for (int step = 0; step < cores * maxTransfer; ++step) {
        int donor = -1, receiver = -1;
        uint64_t latest = 0, earliest = ~0ULL;
        for (int i = 0; i < cores; ++i) {
            uint64_t finish = cost[i] * quota[i];
            if (assigned[i] - quota[i] < donorLimit && finish > latest) {
                latest = finish;
                donor = i;
            }
            if (quota[i] - assigned[i] < transferLimit && finish + cost[i] < earliest) {
                earliest = finish + cost[i];
                receiver = i;
            }
        }
        if (latest <= earliest || donor < 0 || receiver < 0) break;
        --quota[donor];
        ++quota[receiver];
    }
    mapping.Rebalance(get_block_idx(), assigned, quota);
}
}

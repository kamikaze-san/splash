#include "metal/abi/LoopRes.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// A LoopRes router's kernels (ops/LoopRes.cpp): the silu of a step's
// low-rank query rows and the route of one site, on the rows of a step of a
// looped dense Qwen3.8 target (model/Qwen3_8Loop.hpp). The bank holds each
// row's residuals raw, a slot each; the route computes every source's Gemma
// RMS norm from the bank as it reads it, its logits per head over the site's
// sources, and mixes the raw values, fp32, stored bf16. Where a step's rows
// are few the route folds the query chain into itself (the pattern of Qwen4's
// lowInDown epilogue: a step folded into the kernel that reads it): the
// entering residual fills its bank slot, its Gemma norm feeds the site's
// low-rank down projection (rounded as the chain's own kernels round it),
// the silu of those rows and the up projection, whose values the route's
// logits read per head -- one dispatch a site.

// silu of the query's low-rank rows, in place.
kernel void loopres_silu(device bfloat *low [[buffer(0)]], constant LoopResSiluParams &p [[buffer(1)]],
                         uint index [[thread_position_in_grid]]) {
  if (index >= ulong(p.rows) * p.values) return;
  low[index] = bfloat(splash_silu(float(low[index])));
}

// The route of one site: a threadgroup per row, a simdgroup a head. Each
// thread holds its head's strided columns; per source, every thread of the
// row's simdgroups sums its columns' squares for the source's inverse RMS
// (rms_inverse.h), and each simdgroup its head's dot of the query with the
// source's normalized key and k_loop row, scaled and biased into its head's
// logit; then each head softmaxes its logits over the sources, and every
// thread accumulates its columns' mixture of the raw values.
template <uint Heads, uint HeadDimension, uint Maximum>
inline void loopres_route_row(device bfloat *residual, device bfloat *bank,
                              device const float *query, device const float *pseudo,
                              device const float *keyNorm, device const float *kLoop,
                              device const float *relBias, device const LoopResSource *sources,
                              device const float *queryNorm, device const float *down,
                              device const float *up, constant LoopResRouteParams &p, uint row, uint tid,
                              uint lane, uint sg, threadgroup float *scratch) {
  constexpr uint kSimdgroups = LOOP_RES_ROW_THREADS / 32;
  constexpr uint kColumns = HeadDimension / 32;
  static_assert(HeadDimension % 32 == 0, "a route's head holds whole lanes of columns");
  static_assert(Heads == kSimdgroups, "a route's heads name its simdgroups");
  threadgroup float *const logits = scratch + kSimdgroups + 1;
  threadgroup float *const low = logits + Heads * Maximum;
  const uint head = sg;
  const ulong rowBase = ulong(row) * p.hidden;
  const ulong headBase = ulong(head) * HeadDimension;
  // The insert: the entering residual fills its bank slot, which the
  // mixture's current source and the sites after it read, before the route
  // replaces the residual.
  if (p.insert != LOOP_RES_NO_SLOT) {
    device bfloat *const slot = bank + ulong(p.insert) * p.bankStride + rowBase;
    for (uint column = tid; column < p.hidden; column += LOOP_RES_ROW_THREADS)
      slot[column] = residual[rowBase + column];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // The query of this thread's columns: its projection's row and the site's
  // w_pseudo row -- the chain's rows where a step's chain has written them,
  // or the chain itself where the route folds it.
  float q[kColumns];
  if (!p.fold) {
    for (uint i = 0; i < kColumns; ++i) {
      const uint column = uint(headBase) + lane + 32 * i;
      q[i] = query[rowBase + column] + pseudo[ulong(p.site) * p.hidden + column];
    }
  } else {
    // The chain: the residual's Gemma RMS norm (its squares a thread's
    // strided columns, reduced over the threadgroup), the site's down
    // projection of the normed row rounded to bf16 as the chain's own silu
    // kernel takes it, and the up projection of those silu'd rows.
    float squares = 0;
    for (uint i = 0; i < p.hidden / LOOP_RES_ROW_THREADS; ++i) {
      const float value = float(residual[rowBase + tid + LOOP_RES_ROW_THREADS * i]);
      squares += value * value;
    }
    const float inverse = rms_inverse_of_sums<kSimdgroups>(squares, p.hidden, scratch, tid, lane, sg);
    // A simdgroup an eighth of the rank's rows, its lanes the row's columns:
    // low[j] = silu(bf16(A[j] . y)), bf16 both times as the chain rounds it.
    const uint per = p.rank / kSimdgroups;
    for (uint local = 0; local < per; ++local) {
      const uint j = sg * per + local;
      float dot = 0;
      for (uint i = 0; i < p.hidden / 32; ++i) {
        const uint column = lane + 32 * i;
        dot += float(down[ulong(j) * p.hidden + column]) *
               (float(residual[rowBase + column]) * inverse * queryNorm[column]);
      }
      const float dotSum = simd_sum(dot);
      if (lane == 0) low[j] = float(bfloat(splash_silu(float(bfloat(dotSum)))));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < kColumns; ++i) {
      const uint column = uint(headBase) + lane + 32 * i;
      float sum = 0;
      for (uint j = 0; j < p.rank; ++j) sum += up[ulong(column) * p.rank + j] * low[j];
      q[i] = sum + pseudo[ulong(p.site) * p.hidden + column];
    }
  }
  for (uint j = 0; j < p.sources; ++j) {
    const device LoopResSource &source = sources[j];
    device const bfloat *values = bank + ulong(source.slot) * p.bankStride + rowBase;
    float squares = 0;
    for (uint i = 0; i < kColumns; ++i) {
      const float value = float(values[headBase + lane + 32 * i]);
      squares += value * value;
    }
    const float inverse = rms_inverse_of_sums<kSimdgroups>(squares, p.hidden, scratch, tid, lane, sg);
    float dot = 0;
    for (uint i = 0; i < kColumns; ++i) {
      const uint column = uint(headBase) + lane + 32 * i;
      const float key = float(values[column]) * inverse * keyNorm[column] +
                       float(kLoop[ulong(source.key) * p.hidden + column]);
      dot += q[i] * key;
    }
    const float dotSum = simd_sum(dot);
    if (lane == 0)
      logits[ulong(head) * Maximum + j] = dotSum * p.scale +
                                          relBias[(ulong(p.site) * Heads + head) * p.keyRows + source.bias];
    // Every thread has taken its inverse before the next source's squares
    // write the scratch it came from.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Each head's softmax over its sources, every thread of its simdgroup
  // alike, then its columns' mixture of the sources' raw values.
  float maximum = -INFINITY;
  for (uint j = 0; j < p.sources; ++j) maximum = max(maximum, logits[ulong(head) * Maximum + j]);
  float alpha[Maximum], total = 0;
  for (uint j = 0; j < p.sources; ++j) {
    alpha[j] = exp(logits[ulong(head) * Maximum + j] - maximum);
    total += alpha[j];
  }
  float mixture[kColumns] = {};
  for (uint j = 0; j < p.sources; ++j) {
    const float weight = alpha[j] / total;
    device const bfloat *values = bank + ulong(sources[j].slot) * p.bankStride + rowBase;
    for (uint i = 0; i < kColumns; ++i) mixture[i] += weight * float(values[headBase + lane + 32 * i]);
  }
  for (uint i = 0; i < kColumns; ++i)
    residual[rowBase + headBase + lane + 32 * i] = bfloat(mixture[i]);
}

#define LOOP_RES_ROUTE_KERNELS(heads, headDimension)                                                            \
  kernel void loopres_route_##heads##_##headDimension(                                                          \
      device bfloat *residual [[buffer(0)]], device bfloat *bank [[buffer(1)]],                                 \
      device const float *query [[buffer(2)]], device const float *pseudo [[buffer(3)]],                        \
      device const float *keyNorm [[buffer(4)]], device const float *kLoop [[buffer(5)]],                       \
      device const float *relBias [[buffer(6)]], device const LoopResSource *sources [[buffer(7)]],              \
      device const float *queryNorm [[buffer(8)]], device const float *down [[buffer(9)]],                      \
      device const float *up [[buffer(10)]], constant LoopResRouteParams &p [[buffer(11)]],                      \
      uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float scratch[LOOP_RES_ROW_THREADS / 32 + 1 + heads * LOOP_RES_MAXIMUM_SOURCES +                \
                              LOOP_RES_MAXIMUM_RANK];                                                           \
    if (row >= p.rows) return;                                                                                  \
    loopres_route_row<heads, headDimension, LOOP_RES_MAXIMUM_SOURCES>(residual, bank, query, pseudo, keyNorm,   \
                                                                       kLoop, relBias, sources, queryNorm,      \
                                                                       down, up, p, row, tid, lane, sg,         \
                                                                       scratch);                                 \
  }

LOOP_RES_ROUTE_SHAPES(LOOP_RES_ROUTE_KERNELS)

#undef LOOP_RES_ROUTE_KERNELS

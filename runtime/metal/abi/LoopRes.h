#pragma once

// The contract of the LoopRes kernels (kernels/shared/loopres.metal,
// ops/LoopRes.cpp): a looped dense Qwen3.8 target's router, which a LoopRes
// adapter's weights (model/Qwen3_8Loop.hpp) serve. Its bank holds a row's
// residuals raw (bf16, a slot each); its query is a low-rank projection of the
// residual entering a site, and its route replaces that residual with a
// per-head softmax mixture of the bank's slots.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Threads of the route kernel's threadgroups: one a row, a simdgroup a head.
#define LOOP_RES_ROW_THREADS 256u
// The most sources a site's mixture reads (model/Qwen3_8Loop.hpp's
// kLoopResMaximumSources): the prelude's output, a superblock's output of
// every pass, and this pass's earlier ones.
#define LOOP_RES_MAXIMUM_SOURCES 33u

// The (heads, head dimension) pairs the route kernel is compiled for, each as
// X(heads, head dimension). A pair's heads name its kernel with its head
// dimension, and a simdgroup of its threadgroup takes each of them.
#define LOOP_RES_ROUTE_SHAPES(X) X(8, 640)
#ifndef __METAL_VERSION__
// Whether the route kernel is compiled for `heads` heads of `headDimension`
// values each.
inline bool loopres_route_compiled(uint32_t heads, uint32_t headDimension) {
#define LOOP_RES_ROUTE_SHAPE_MATCHES(shapeHeads, shapeHeadDimension) \
  (heads == shapeHeads && headDimension == shapeHeadDimension) ||
  return LOOP_RES_ROUTE_SHAPES(LOOP_RES_ROUTE_SHAPE_MATCHES) false;
#undef LOOP_RES_ROUTE_SHAPE_MATCHES
}
#endif

// One source of a site's mixture: the bank slot it reads, the k_loop row and
// the rel_bias column it adds, as the adapter's source tables hold them
// (model/Qwen3_8Loop.hpp).
struct LoopResSource {
  uint32_t slot;
  uint32_t key;
  uint32_t bias;
};

static_assert(sizeof(LoopResSource) == 12, "a LoopRes source is 12 bytes on both sides");

// The route of one site: the residual rows it replaces, over `sources`
// sources, its query the low-rank rows of the residual entering it (the bank
// slot its site's table names last) plus its w_pseudo row.
struct LoopResRouteParams {
  uint32_t rows;
  uint32_t sources;
  uint32_t site;
  uint32_t hidden;
  uint32_t heads;
  uint32_t headDimension;
  uint32_t keyRows;
  uint32_t bankStride;
  float scale;
};

static_assert(sizeof(LoopResRouteParams) == 36, "LoopRes route parameters are 36 bytes on both sides");

// The silu of a step's low-rank query rows, in place.
struct LoopResSiluParams {
  uint32_t rows;
  uint32_t values;
};

static_assert(sizeof(LoopResSiluParams) == 8, "LoopRes silu parameters are 8 bytes on both sides");

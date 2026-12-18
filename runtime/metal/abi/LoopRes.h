#pragma once

// The contract of the LoopRes kernels (kernels/shared/loopres.metal,
// ops/LoopRes.cpp): a looped dense Qwen3.8 target's router, which a LoopRes
// adapter's weights (model/Qwen3_8Loop.hpp) serve. Its bank holds a row's
// residuals raw (bf16, a slot each); its query is a low-rank projection of the
// residual entering a site, and its route replaces that residual with a
// per-head softmax mixture of the bank's slots. The route folds the query
// chain (the pattern of Qwen4's lowInDown epilogue: a step folded into the
// kernel that reads it) and the bank's insert where a step's rows are few,
// so that a decode step's router costs one dispatch a site.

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
// The most low-rank rows a route's query chain takes (its adapter's
// manifest's loopres_query_rank): a folded chain holds them in its
// threadgroup, a simdgroup an eighth of them; a manifest naming more (or a
// rank no whole simdgroup serves) is refused at plan time.
#define LOOP_RES_MAXIMUM_RANK 256u
// The bank slot a route fills with the residual entering it, none: a route
// runs at an index whose insert it folds, writing the slot its site's table
// names last before it reads the bank.
#define LOOP_RES_NO_SLOT 0xffffffffu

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
// slot its site's table names last) plus its w_pseudo row -- read from
// `query` where a step's chain has written it, or computed from the chain
// weights (`fold`: the residual's Gemma norm, its down projection of `rank`
// rows, their silu and the up projection) where a step's rows are few
// enough that its projections' weights stay in cache. The entering residual
// fills the bank slot `insert` first (LOOP_RES_NO_SLOT: already filled).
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
  uint32_t rank;
  uint32_t insert;
  uint32_t fold;
};

static_assert(sizeof(LoopResRouteParams) == 48, "LoopRes route parameters are 48 bytes on both sides");

// The silu of a step's low-rank query rows, in place.
struct LoopResSiluParams {
  uint32_t rows;
  uint32_t values;
};

static_assert(sizeof(LoopResSiluParams) == 8, "LoopRes silu parameters are 8 bytes on both sides");

#pragma once

// A LoopRes router's steps (kernels/shared/loopres.metal): the silu of a
// step's low-rank query rows between their projections, and the route of one
// site, which replaces the residual rows entering it with its per-head
// softmax mixture of the bank's slots. A looped dense Qwen3.8 target runs
// them (model/QwenTarget.cpp) on the weights a LoopRes adapter loaded
// (model/Qwen3_8Loop.hpp). The query chain (the residual's Gemma norm, its
// down projection, the silu of those rows and the up projection) dispatches
// apart through the float kernels at every width -- their tiles read a
// site's projection weights once whatever a step's rows, where a route that
// folded the chain into itself would re-read them a row a threadgroup -- and
// the routes read the query rows it wrote, filling the bank slot their
// tables name last before they read the bank.

#include "metal/CommandGraph.hpp"
#include "metal/abi/LoopRes.h"

#include <cstdint>
#include <string>

namespace splash::ops {

// The buffers the route of one site binds: the residual rows it replaces,
// the bank's slots, the query's low-rank rows (the site's up projection's
// output), the adapter's w_pseudo rows (a site's each), its key norm (the
// bank's Gemma 1 + w), its k_loop rows, its rel_bias, and the site's
// sources.
struct LoopResRoute final {
  metal::MetalBuffer residual, bank, query, pseudo, keyNorm, kLoop, relBias, sources;
  // The bank slot the entering residual fills before the route reads it
  // (LOOP_RES_NO_SLOT: it is filled already).
  uint32_t insert = LOOP_RES_NO_SLOT;
};

// The shape a LoopRes adapter's weights serve: the target's hidden size, the
// router's heads, k_loop's rows the adapter's image holds (its sites' source
// tables name them), rel_bias's columns, the bank's slots, the sites its
// rel_bias and w_pseudo rows and source tables hold, and the query's low
// rank a folded route's chain runs (none where the route reads its query).
struct LoopResShape final {
  uint32_t hidden = 0;
  uint32_t heads = 0;
  uint32_t kLoopRows = 0;
  uint32_t keyRows = 0;
  uint32_t slots = 0;
  uint32_t sites = 0;
  uint32_t rank = 0;
};

class LoopRes final {
public:
  // silu of `rows` rows of `values` low-rank values each, in place.
  static void addSilu(metal::CommandGraph &graph, metal::MetalBuffer low, uint32_t rows, uint32_t values);
  // The route of `site` over `rows` rows: each row's sources, their mixture
  // replacing its residual rows, of a shape the route kernel is compiled for
  // (loopres_route_compiled).
  static void addRoute(metal::CommandGraph &graph, LoopResRoute route, LoopResShape shape, uint32_t rows,
                       uint32_t site);
  // The route kernel's name of `heads` heads of `headDimension` values each.
  [[nodiscard]] static std::string routeKernel(uint32_t heads, uint32_t headDimension);
};

} // namespace splash::ops

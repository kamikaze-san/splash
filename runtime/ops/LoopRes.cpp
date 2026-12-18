#include "ops/LoopRes.hpp"

#include "ops/BufferExtent.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kThreads = LOOP_RES_ROW_THREADS;

uint64_t bfloat16Bytes(uint64_t rows, uint64_t width) { return rows * width * sizeof(uint16_t); }
uint64_t float32Bytes(uint64_t rows, uint64_t width) { return rows * width * sizeof(float); }

void requireShape(LoopResShape shape) {
  if (!shape.hidden || !shape.heads || shape.hidden % shape.heads || !shape.kLoopRows || !shape.keyRows ||
      !shape.slots || !shape.sites || shape.sites > shape.slots)
    throw std::invalid_argument("invalid LoopRes shape");
  if (shape.slots > LOOP_RES_MAXIMUM_SOURCES)
    throw std::invalid_argument("a LoopRes bank holds more slots than a site reads sources");
  if (shape.rank && (shape.rank % 8 || shape.rank > LOOP_RES_MAXIMUM_RANK))
    throw std::invalid_argument("a LoopRes query's rank must be a whole simdgroup's of at most " +
                                 std::to_string(LOOP_RES_MAXIMUM_RANK) + " rows, not " +
                                 std::to_string(shape.rank));
}

} // namespace

std::string LoopRes::routeKernel(uint32_t heads, uint32_t headDimension) {
  if (!loopres_route_compiled(heads, headDimension))
    throw std::invalid_argument("no LoopRes route kernel for " + std::to_string(heads) + " heads of " +
                                std::to_string(headDimension) + " values");
  return "loopres_route_" + std::to_string(heads) + "_" + std::to_string(headDimension);
}

void LoopRes::addSilu(metal::CommandGraph &graph, metal::MetalBuffer low, uint32_t rows, uint32_t values) {
  if (!rows || !values) throw std::invalid_argument("invalid LoopRes silu");
  requireBytes(low, bfloat16Bytes(rows, values), "LoopRes low-rank rows");
  const LoopResSiluParams params{rows, values};
  graph.add("loopres_silu", {std::move(low)}, params,
            {(uint64_t{rows} * values + kThreads - 1) / kThreads, 1, 1}, {kThreads, 1, 1});
}

void LoopRes::addRoute(metal::CommandGraph &graph, LoopResRoute route, LoopResShape shape, uint32_t rows,
                       uint32_t site) {
  requireShape(shape);
  if (!rows || site >= shape.sites) throw std::invalid_argument("invalid LoopRes route");
  const uint32_t headDimension = shape.hidden / shape.heads;
  const std::string kernel = routeKernel(shape.heads, headDimension);
  const uint32_t sources = static_cast<uint32_t>(route.sources.sizeBytes() / sizeof(LoopResSource));
  if (!sources || sources > shape.slots)
    throw std::invalid_argument("a LoopRes site reads no sources or more than its bank holds");
  if (route.insert != LOOP_RES_NO_SLOT && route.insert >= shape.slots)
    throw std::invalid_argument("a LoopRes route fills a bank slot it does not hold");
  if (route.fold && !shape.rank)
    throw std::invalid_argument("a folded LoopRes route names no query rank");
  // The bank's slots sit a step's rows apart; the route kernel takes the
  // stride in values with its parameters.
  const uint64_t bankStride = uint64_t{rows} * shape.hidden;
  if (bankStride > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("a LoopRes bank's slots sit further apart than its kernel indexes");
  const float scale = std::sqrt(1.0F / static_cast<float>(headDimension));
  requireBytes(route.residual, bfloat16Bytes(rows, shape.hidden), "LoopRes residual");
  requireBytes(route.bank, bfloat16Bytes(shape.slots, bankStride), "LoopRes bank");
  requireBytes(route.query, float32Bytes(rows, shape.hidden), "LoopRes query");
  requireBytes(route.pseudo, float32Bytes(shape.sites, shape.hidden), "LoopRes w_pseudo");
  requireBytes(route.keyNorm, float32Bytes(1, shape.hidden), "LoopRes key norm");
  requireBytes(route.kLoop, float32Bytes(shape.kLoopRows, shape.hidden), "LoopRes k_loop");
  requireBytes(route.relBias, float32Bytes(uint64_t{shape.sites} * shape.heads * shape.keyRows, 1),
               "LoopRes rel_bias");
  if (route.fold) {
    requireBytes(route.queryNorm, float32Bytes(1, shape.hidden), "LoopRes query norm");
    requireBytes(route.down, float32Bytes(shape.rank, shape.hidden), "LoopRes query down");
    requireBytes(route.up, float32Bytes(shape.hidden, shape.rank), "LoopRes query up");
  }
  const LoopResRouteParams params{rows,          sources,               site,
                                  shape.hidden,  shape.heads,           headDimension,
                                  shape.keyRows, uint32_t(bankStride),  scale,
                                  shape.rank,    route.insert,          route.fold ? 1u : 0u};
  // A route that reads its query binds no chain weights, but its kernel
  // holds a binding a slot: the query's rows stand in, unread.
  metal::MetalBuffer queryNorm = route.fold ? route.queryNorm : route.query,
                     down = route.fold ? route.down : route.query, up = route.fold ? route.up : route.query;
  graph.add(std::move(kernel),
            {std::move(route.residual), std::move(route.bank), std::move(route.query), std::move(route.pseudo),
             std::move(route.keyNorm), std::move(route.kLoop), std::move(route.relBias),
             std::move(route.sources), std::move(queryNorm), std::move(down), std::move(up)},
            params, {rows, 1, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops

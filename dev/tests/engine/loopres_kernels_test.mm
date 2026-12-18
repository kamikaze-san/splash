// A LoopRes router's kernels (kernels/shared/loopres.metal) through
// ops::LoopRes, against fp32 CPU references of the router the authors'
// plugin runs (out/loopres_oracle.py's math, which the round's golden
// tensors pin): the silu of a step's low-rank query rows, and the route of a
// site, which replaces the residual rows entering it with their per-head
// softmax mixture of the bank's raw slots, the sources' Gemma-normalized
// keys and k_loop rows scaled and rel_bias biased -- plain, and folded, the
// query chain and the bank's insert inside the route kernel, as a decode
// step's few rows run it -- at the shape the model's authors ship (a site of
// 9 sources, its first, and the exit's 17, over 1 to 64 rows) and at another
// checkpoint's shape, whose adapter the model's own files load and whose
// first site runs both ways; each buffer the kernels reach, at its extent
// and one element short; and the refusal of shapes no route kernel is
// compiled for, of sites past the adapter's, of a fold without a rank, of an
// insert past the bank's slots and of a rank past the kernels' bound.
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/model/Qwen3_8.hpp"
#include "../../../runtime/model/Qwen3_8Loop.hpp"
#include "../../../runtime/ops/Linear.hpp"
#include "../../../runtime/ops/LoopRes.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
namespace ops = splash::ops;
namespace model = splash::model;
namespace test = splash::test;

int failures = 0;
void check(bool ok, const std::string &what) {
  std::cout << what << (ok ? " ok" : " FAIL") << '\n';
  if (!ok) ++failures;
}

uint16_t bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}
float f32(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}
double silu(double x) { return x / (1.0 + std::exp(-x)); }

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = backend.allocateBuffer(std::max<uint64_t>(values.size() * sizeof(T), 16), BufferStorage::Shared,
                                              "loopres-test");
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
template <class T> std::vector<T> download(const MetalBuffer &buffer, size_t count) {
  std::vector<T> out(count);
  std::memcpy(out.data(), buffer.contents(), count * sizeof(T));
  return out;
}
std::vector<float> randoms(std::mt19937 &rng, size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (float &x : v) x = d(rng);
  return v;
}
std::vector<uint16_t> bf16s(const std::vector<float> &v) {
  std::vector<uint16_t> out(v.size());
  std::transform(v.begin(), v.end(), out.begin(), [](float x) { return bf16(x); });
  return out;
}

void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}

using Extents = std::initializer_list<splash::test::BufferExtent>;

// The dense family's hidden size and the attention period its loops run
// their superblocks over, of the layout every shape here loops.
constexpr uint32_t kHidden = model::Qwen3_8Layout{}.hiddenSize,
                   kPeriod = model::Qwen3_8Layout{}.fullAttentionPeriod;
constexpr float kEpsilon = 1e-6F;

// A LoopRes adapter's loop shape, as its manifest names it: the loop's span
// and passes, the query's low rank and the heads its routes mix over, and
// the most loops its weights hold keys for. Everything else a route touches
// follows: the loop's superblocks, its sites, the bank's slots, the k_loop
// rows the sites' tables name and the rows their keys and biases hold.
struct LoopShape final {
  uint32_t first, end, passes, rank, heads, maxLoops;
  [[nodiscard]] constexpr uint32_t superblocks() const noexcept { return (end - first) / kPeriod; }
  [[nodiscard]] constexpr uint32_t sites() const noexcept { return superblocks() + 1; }
  [[nodiscard]] constexpr uint32_t slots() const noexcept { return 1 + passes * superblocks(); }
  [[nodiscard]] constexpr uint32_t loopRows() const noexcept { return slots(); }
  [[nodiscard]] constexpr uint32_t keyRows() const noexcept { return 1 + maxLoops * superblocks(); }
  [[nodiscard]] model::Qwen3_8Layout layout() const noexcept {
    return model::Qwen3_8Layout{}.withLoop(first, end, passes, rank, heads);
  }
};

// The shape the model's authors ship: layers 16 to 48 twice, 128-rank
// queries over 8 heads, keys for three loops at the most.
constexpr LoopShape kFamily{16, 48, 2, 128, 8, 3};
// Another checkpoint's shape, nothing of the family's but its target: layers
// 8 to 24 twice, 64-rank queries, keys for three loops, a window of one pass.
constexpr LoopShape kOther{8, 24, 2, 64, 8, 3};

// The site's sources the model's adapter derives (model/Qwen3_8Loop.cpp's
// loopResSources) at a shape: the prelude, the pass before's superblocks and
// this pass's own, the current residual last.
std::vector<model::LoopResSources> tablesOf(const LoopShape &shape) {
  return model::loopResSources(shape.layout());
}

// The route's rows of `source` sources over `rows` rows, as the kernel runs
// them at `shape`: every buffer random, its reference the plugin's math in
// fp32.
void routeTest(MetalBackend &backend, const LoopShape &shape, uint32_t rows, uint32_t site, uint32_t sources,
               uint32_t seed) {
  const std::vector<model::LoopResSources> tables = tablesOf(shape);
  if (site >= tables.size())
    throw std::logic_error("the shape holds no site " + std::to_string(site));
  const model::LoopResSources &table = tables[site];
  if (table.count != sources)
    throw std::logic_error("the site's sources are not the table's: " + std::to_string(table.count) +
                           " vs " + std::to_string(sources) + " at site " + std::to_string(site));
  const uint32_t slots = shape.slots(), sites = shape.sites(), heads = shape.heads,
                 keyRows = shape.keyRows(), loopRows = shape.loopRows();
  std::mt19937 rng(seed);
  const float headDimension = float(kHidden) / heads, scale = std::sqrt(1.0F / headDimension);
  const std::vector<uint16_t> bank = bf16s(randoms(rng, uint64_t{slots} * rows * kHidden, 1.5f));
  const std::vector<float> query = randoms(rng, uint64_t{rows} * kHidden, 0.5f);
  const std::vector<float> pseudo = randoms(rng, uint64_t{sites} * kHidden, 0.5f);
  const std::vector<float> keyNorm = randoms(rng, kHidden, 0.25f);
  const std::vector<float> kLoop = randoms(rng, uint64_t{loopRows} * kHidden, 0.05f);
  const std::vector<float> relBias = randoms(rng, uint64_t{sites} * heads * keyRows, 0.75f);
  const std::vector<uint16_t> residual = bf16s(randoms(rng, uint64_t{rows} * kHidden, 1.0f));
  std::vector<LoopResSource> bound;
  for (uint32_t source = 0; source < sources; ++source)
    bound.push_back({table.slots[source], table.keys[source], table.biases[source]});

  // The reference: per row and head, the source's inverse RMS over the row,
  // the query's dot with its normalized key and k_loop row, scaled and
  // biased, softmax over the sources, and the mixture of the raw values.
  std::vector<uint16_t> want(uint64_t{rows} * kHidden);
  for (uint32_t row = 0; row < rows; ++row) {
    std::vector<float> mixed(uint64_t{kHidden}, 0.0F);
    for (uint32_t head = 0; head < heads; ++head) {
      std::vector<float> logit(sources);
      for (uint32_t source = 0; source < sources; ++source) {
        const uint32_t slot = table.slots[source];
        double squares = 0;
        for (uint32_t column = 0; column < kHidden; ++column) {
          const float value = f32(bank[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          squares += double(value) * value;
        }
        const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
        double dot = 0;
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column) {
          const float banked = f32(bank[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          const float key = banked * inverse * keyNorm[column] +
                            kLoop[uint64_t{table.keys[source]} * kHidden + column];
          dot += double(query[uint64_t{row} * kHidden + column] + pseudo[uint64_t{site} * kHidden + column]) * key;
        }
        logit[source] = float(dot) * scale +
                        relBias[(uint64_t{site} * heads + head) * keyRows + table.biases[source]];
      }
      const float maximum = *std::max_element(logit.begin(), logit.end());
      std::vector<float> alpha(sources);
      float total = 0;
      for (uint32_t source = 0; source < sources; ++source) {
        alpha[source] = std::exp(logit[source] - maximum);
        total += alpha[source];
      }
      for (uint32_t source = 0; source < sources; ++source)
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column)
          mixed[column] +=
              alpha[source] / total * f32(bank[uint64_t{table.slots[source]} * rows * kHidden +
                                          uint64_t{row} * kHidden + column]);
    }
    for (uint32_t column = 0; column < kHidden; ++column)
      want[uint64_t{row} * kHidden + column] = bf16(mixed[column]);
  }

  const MetalBuffer boundBuffer = upload(backend, bound);
  MetalBuffer output = upload(backend, residual);
  {
    CommandGraph graph;
    ops::LoopRes::addRoute(graph,
                           {.residual = output, .bank = upload(backend, bank), .query = upload(backend, query),
                            .pseudo = upload(backend, pseudo), .keyNorm = upload(backend, keyNorm),
                            .kLoop = upload(backend, kLoop), .relBias = upload(backend, relBias),
                            .sources = boundBuffer},
                           {.hidden = kHidden, .heads = heads, .kLoopRows = loopRows, .keyRows = keyRows, .slots = slots,
                            .sites = sites},
                           rows, site);
    run(backend, graph);
  }
  // The mixture replaces the residual within a bf16 step of it; the sums
  // its softmax weights hold to one within fp32's rounding.
  const std::vector<uint16_t> got = download<uint16_t>(output, uint64_t{rows} * kHidden);
  bool same = true;
  uint64_t mismatches = 0;
  uint32_t firstRow = rows;
  for (size_t index = 0; index < got.size(); ++index) {
    const double g = f32(got[index]), w = f32(want[index]);
    if (std::fabs(g - w) > std::fabs(w) * (1.0 / 128) + 1e-3) {
      if (mismatches < 3)
        std::cout << "  mismatch at " << index << " (row " << index / kHidden << "): got " << g << " want " << w
                  << '\n';
      ++mismatches;
      firstRow = std::min<uint32_t>(firstRow, uint32_t(index / kHidden));
      same = false;
    }
  }
  if (mismatches) std::cout << "  " << mismatches << " mismatching values, first row " << firstRow << '\n';
  check(same, "loopres route over " + std::to_string(rows) + " rows, site " + std::to_string(site) + " of " +
                  std::to_string(sources) + " sources");
}

// The route's rows of `source` sources over `rows` rows with the query chain
// folded into the kernel (the fold a decode step's routes run): the entering
// residual fills its bank slot, whose Gemma norm the site's down projection
// takes, silu'd and up-projected inside the route, against the plugin's math
// in fp32. The bank's current slot starts as garbage the insert overwrites.
void foldTest(MetalBackend &backend, const LoopShape &shape, uint32_t rows, uint32_t site, uint32_t sources,
              uint32_t seed) {
  const std::vector<model::LoopResSources> tables = tablesOf(shape);
  if (site >= tables.size())
    throw std::logic_error("the shape holds no site " + std::to_string(site));
  const model::LoopResSources &table = tables[site];
  if (table.count != sources)
    throw std::logic_error("the site's sources are not the table's: " + std::to_string(table.count) +
                           " vs " + std::to_string(sources) + " at site " + std::to_string(site));
  const uint32_t slots = shape.slots(), sites = shape.sites(), heads = shape.heads,
                 keyRows = shape.keyRows(), loopRows = shape.loopRows(), rank = shape.rank;
  std::mt19937 rng(seed);
  const float headDimension = float(kHidden) / heads, scale = std::sqrt(1.0F / headDimension);
  const std::vector<uint16_t> bank = bf16s(randoms(rng, uint64_t{slots} * rows * kHidden, 1.5f));
  const std::vector<uint16_t> residual = bf16s(randoms(rng, uint64_t{rows} * kHidden, 1.0f));
  const std::vector<float> queryNorm = randoms(rng, kHidden, 0.25f);
  const std::vector<float> down = randoms(rng, uint64_t{rank} * kHidden, 0.05f);
  const std::vector<float> up = randoms(rng, uint64_t{kHidden} * rank, 0.05f);
  const std::vector<float> pseudo = randoms(rng, uint64_t{sites} * kHidden, 0.5f);
  const std::vector<float> keyNorm = randoms(rng, kHidden, 0.25f);
  const std::vector<float> kLoop = randoms(rng, uint64_t{loopRows} * kHidden, 0.05f);
  const std::vector<float> relBias = randoms(rng, uint64_t{sites} * heads * keyRows, 0.75f);
  const uint32_t current = table.current();
  std::vector<LoopResSource> bound;
  for (uint32_t source = 0; source < sources; ++source)
    bound.push_back({table.slots[source], table.keys[source], table.biases[source]});

  // The bank the route's insert writes: its current slot the residual rows.
  std::vector<uint16_t> inserted = bank;
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t column = 0; column < kHidden; ++column)
      inserted[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column] =
          residual[uint64_t{row} * kHidden + column];

  // The reference: the folded chain -- the residual's Gemma norm, its down
  // projection rounded as the chain's kernels round it, the silu of those
  // rows and the up projection -- then the route of routeTest's math over
  // the inserted bank.
  std::vector<uint16_t> want(uint64_t{rows} * kHidden);
  std::vector<float> query(uint64_t{rows} * kHidden);
  for (uint32_t row = 0; row < rows; ++row) {
    double squares = 0;
    for (uint32_t column = 0; column < kHidden; ++column) {
      const float value = f32(residual[uint64_t{row} * kHidden + column]);
      squares += double(value) * value;
    }
    const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
    std::vector<float> normed(kHidden);
    for (uint32_t column = 0; column < kHidden; ++column)
      normed[column] = f32(residual[uint64_t{row} * kHidden + column]) * inverse * queryNorm[column];
    std::vector<float> low(rank);
    for (uint32_t output = 0; output < rank; ++output) {
      double sum = 0;
      for (uint32_t column = 0; column < kHidden; ++column)
        sum += double(down[uint64_t{output} * kHidden + column]) * normed[column];
      low[output] = f32(bf16(float(sum)));
    }
    for (uint32_t output = 0; output < rank; ++output)
      low[output] = f32(bf16(float(silu(low[output]))));
    for (uint32_t column = 0; column < kHidden; ++column) {
      double sum = 0;
      for (uint32_t output = 0; output < rank; ++output)
        sum += double(up[uint64_t{column} * rank + output]) * low[output];
      query[uint64_t{row} * kHidden + column] = float(sum);
    }
    std::vector<float> mixed(uint64_t{kHidden}, 0.0F);
    for (uint32_t head = 0; head < heads; ++head) {
      std::vector<float> logit(sources);
      for (uint32_t source = 0; source < sources; ++source) {
        const uint32_t slot = table.slots[source];
        double keySquares = 0;
        for (uint32_t column = 0; column < kHidden; ++column) {
          const float value = f32(inserted[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          keySquares += double(value) * value;
        }
        const float keyInverse = float(std::sqrt(kHidden / (keySquares + double(kEpsilon) * kHidden)));
        double dot = 0;
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column) {
          const float banked = f32(inserted[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          const float key = banked * keyInverse * keyNorm[column] +
                            kLoop[uint64_t{table.keys[source]} * kHidden + column];
          dot += double(query[uint64_t{row} * kHidden + column] + pseudo[uint64_t{site} * kHidden + column]) * key;
        }
        logit[source] = float(dot) * scale +
                        relBias[(uint64_t{site} * heads + head) * keyRows + table.biases[source]];
      }
      const float maximum = *std::max_element(logit.begin(), logit.end());
      std::vector<float> alpha(sources);
      float total = 0;
      for (uint32_t source = 0; source < sources; ++source) {
        alpha[source] = std::exp(logit[source] - maximum);
        total += alpha[source];
      }
      for (uint32_t source = 0; source < sources; ++source)
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column)
          mixed[column] += alpha[source] / total *
                           f32(inserted[uint64_t{table.slots[source]} * rows * kHidden +
                                        uint64_t{row} * kHidden + column]);
    }
    for (uint32_t column = 0; column < kHidden; ++column)
      want[uint64_t{row} * kHidden + column] = bf16(mixed[column]);
  }

  MetalBuffer output = upload(backend, residual);
  MetalBuffer bankBuffer;
  {
    CommandGraph graph;
    bankBuffer = upload(backend, bank);
    ops::LoopRes::addRoute(graph,
                           {.residual = output, .bank = bankBuffer,
                            .query = upload(backend, std::vector<float>(uint64_t{rows} * kHidden)),
                            .pseudo = upload(backend, pseudo), .keyNorm = upload(backend, keyNorm),
                            .kLoop = upload(backend, kLoop), .relBias = upload(backend, relBias),
                            .sources = upload(backend, bound), .queryNorm = upload(backend, queryNorm),
                            .down = upload(backend, down), .up = upload(backend, up),
                            .insert = current, .fold = true},
                           {.hidden = kHidden, .heads = heads, .kLoopRows = loopRows, .keyRows = keyRows,
                            .slots = slots, .sites = sites, .rank = rank},
                           rows, site);
    run(backend, graph);
  }
  const std::vector<uint16_t> got = download<uint16_t>(output, uint64_t{rows} * kHidden);
  bool same = true;
  uint64_t mismatches = 0;
  for (size_t index = 0; index < got.size(); ++index) {
    // The chain's rows round to bf16 as its own kernels round them; the
    // host's sums round another way at a boundary, so a low-rank value may
    // step one bf16 ulp either way (siluTest's fast exponential, the same
    // step), which the mixture's weights carry.
    const double g = f32(got[index]), w = f32(want[index]);
    if (std::fabs(g - w) > std::fabs(w) * (1.0 / 32) + 4e-3) {
      if (mismatches < 3)
        std::cout << "  mismatch at " << index << " (row " << index / kHidden << "): got " << g << " want " << w
                  << '\n';
      ++mismatches;
      same = false;
    }
  }
  if (mismatches) std::cout << "  " << mismatches << " mismatching values\n";
  check(same, "loopres folded route over " + std::to_string(rows) + " rows, site " + std::to_string(site) +
                  " of " + std::to_string(sources) + " sources");
  // The insert: the route wrote the entering residual into its bank slot.
  const std::vector<uint16_t> bankAfter = download<uint16_t>(bankBuffer, uint64_t{slots} * rows * kHidden);
  bool insertedSame = true;
  for (uint32_t row = 0; row < rows && insertedSame; ++row)
    for (uint32_t column = 0; column < kHidden; ++column)
      if (bankAfter[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column] !=
          residual[uint64_t{row} * kHidden + column]) {
        insertedSame = false;
        break;
      }
  check(insertedSame, "loopres folded route inserts the residual into its bank slot");
}

// The route of a step whose query chain dispatches apart -- the rms norm, the
// down projection, the silu and the up projection the engine runs before it,
// the route reading the query rows the up projection wrote -- against the
// folded route a decode step's few rows run today (foldTest's dispatch) and
// against the plugin's fp32 math. The chain rounds where the folded route
// does not (the normed residual to bf16 on its way into the down
// projection) and sums in another order, so the two paths step a bf16 ulp
// apart; the pinning bound is the mismatch the first run measures, tight.
void chainTest(MetalBackend &backend, const LoopShape &shape, uint32_t rows, uint32_t site, uint32_t sources,
               uint32_t seed) {
  const std::vector<model::LoopResSources> tables = tablesOf(shape);
  if (site >= tables.size())
    throw std::logic_error("the shape holds no site " + std::to_string(site));
  const model::LoopResSources &table = tables[site];
  if (table.count != sources)
    throw std::logic_error("the site's sources are not the table's: " + std::to_string(table.count) +
                           " vs " + std::to_string(sources) + " at site " + std::to_string(site));
  const uint32_t slots = shape.slots(), sites = shape.sites(), heads = shape.heads,
                 keyRows = shape.keyRows(), loopRows = shape.loopRows(), rank = shape.rank;
  std::mt19937 rng(seed);
  const float headDimension = float(kHidden) / heads, scale = std::sqrt(1.0F / headDimension);
  const std::vector<uint16_t> bank = bf16s(randoms(rng, uint64_t{slots} * rows * kHidden, 1.5f));
  const std::vector<uint16_t> residual = bf16s(randoms(rng, uint64_t{rows} * kHidden, 1.0f));
  const std::vector<float> queryNorm = randoms(rng, kHidden, 0.25f);
  const std::vector<float> down = randoms(rng, uint64_t{rank} * kHidden, 0.05f);
  const std::vector<float> up = randoms(rng, uint64_t{kHidden} * rank, 0.05f);
  const std::vector<float> pseudo = randoms(rng, uint64_t{sites} * kHidden, 0.5f);
  const std::vector<float> keyNorm = randoms(rng, kHidden, 0.25f);
  const std::vector<float> kLoop = randoms(rng, uint64_t{loopRows} * kHidden, 0.05f);
  const std::vector<float> relBias = randoms(rng, uint64_t{sites} * heads * keyRows, 0.75f);
  const uint32_t current = table.current();
  std::vector<LoopResSource> bound;
  for (uint32_t source = 0; source < sources; ++source)
    bound.push_back({table.slots[source], table.keys[source], table.biases[source]});

  // The folded route, as a decode step's few rows run it today.
  const MetalBuffer queryNormBuffer = upload(backend, queryNorm), downBuffer = upload(backend, down),
                    upBuffer = upload(backend, up), boundBuffer = upload(backend, bound),
                    bankBuffer = upload(backend, bank);
  const ops::Linear linear(backend.capabilities(), ops::Int8Activations::On, ops::StepKind::Decode);
  MetalBuffer folded = upload(backend, residual);
  {
    CommandGraph graph;
    ops::LoopRes::addRoute(graph,
                           {.residual = folded, .bank = bankBuffer,
                            .query = upload(backend, std::vector<float>(uint64_t{rows} * kHidden)),
                            .pseudo = upload(backend, pseudo), .keyNorm = upload(backend, keyNorm),
                            .kLoop = upload(backend, kLoop), .relBias = upload(backend, relBias),
                            .sources = boundBuffer, .queryNorm = queryNormBuffer, .down = downBuffer,
                            .up = upBuffer, .insert = current, .fold = true},
                           {.hidden = kHidden, .heads = heads, .kLoopRows = loopRows, .keyRows = keyRows,
                            .slots = slots, .sites = sites, .rank = rank},
                           rows, site);
    run(backend, graph);
  }
  // The chain apart, as the engine dispatches it for a step too wide to fold:
  // the Gemma norm of the entering residual, the down projection of its rows,
  // their silu and the up projection, whose rows the route reads.
  MetalBuffer chained = upload(backend, residual);
  {
    CommandGraph graph;
    MetalBuffer normalized = backend.allocateBuffer(uint64_t{rows} * kHidden * 2, BufferStorage::Shared,
                                                    "loopres-test-norm"),
                  low = backend.allocateBuffer(uint64_t{rows} * rank * 2, BufferStorage::Shared,
                                               "loopres-test-low"),
                  query = backend.allocateBuffer(uint64_t{rows} * kHidden * 4, BufferStorage::Shared,
                                                 "loopres-test-query");
    ops::Normalization::addRms(graph, upload(backend, residual), {.buffer = queryNormBuffer, .float32 = true},
                               normalized, kHidden, rows);
    ops::addGgufFloat(graph, normalized, ops::QuantizedSegment::floats(rank, kHidden, downBuffer), low, rows,
                      rank, 0, ops::FloatOutput::BFloat16, linear.ggufFloatTile(rows, rank, ops::QuantizedSegment::kFloat32));
    ops::LoopRes::addSilu(graph, low, rows, rank);
    ops::addGgufFloat(graph, low, ops::QuantizedSegment::floats(kHidden, rank, upBuffer), query, rows, kHidden,
                      0, ops::FloatOutput::Float32, linear.ggufFloatTile(rows, kHidden, ops::QuantizedSegment::kFloat32));
    ops::LoopRes::addRoute(graph,
                           {.residual = chained, .bank = upload(backend, bank), .query = query,
                            .pseudo = upload(backend, pseudo), .keyNorm = upload(backend, keyNorm),
                            .kLoop = upload(backend, kLoop), .relBias = upload(backend, relBias),
                            .sources = boundBuffer, .insert = current, .fold = false},
                           {.hidden = kHidden, .heads = heads, .kLoopRows = loopRows, .keyRows = keyRows,
                            .slots = slots, .sites = sites, .rank = rank},
                           rows, site);
    run(backend, graph);
  }
  const std::vector<uint16_t> foldedRows = download<uint16_t>(folded, uint64_t{rows} * kHidden);
  const std::vector<uint16_t> chainedRows = download<uint16_t>(chained, uint64_t{rows} * kHidden);
  double worst = 0;
  uint64_t beyond = 0;
  for (size_t index = 0; index < foldedRows.size(); ++index) {
    const double difference = std::fabs(f32(foldedRows[index]) - f32(chainedRows[index]));
    const double magnitude = std::max(std::fabs(f32(foldedRows[index])), std::fabs(f32(chainedRows[index])));
    if (difference > magnitude * (1.0 / 128)) ++beyond; // a bf16 step
    worst = std::max(worst, difference / (magnitude + 1e-6));
  }
  std::cout << "  chain vs fold over " << rows << " rows: worst relative " << worst << ", "
            << beyond << " of " << foldedRows.size() << " past a bf16 step\n";
  // The chain's route against the plugin's fp32 math (foldTest's reference
  // over the inserted bank), at foldTest's tolerance: the two paths agree to
  // the tolerance the golden tensors pin.
  double squaresTotal = 0;
  for (uint32_t row = 0; row < rows; ++row) {
    std::vector<uint16_t> inserted = bank;
    for (uint32_t column = 0; column < kHidden; ++column)
      inserted[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column] =
          residual[uint64_t{row} * kHidden + column];
    std::vector<float> normed(kHidden), low(rank);
    double squares = 0;
    for (uint32_t column = 0; column < kHidden; ++column) {
      const float value = f32(residual[uint64_t{row} * kHidden + column]);
      squares += double(value) * value;
    }
    const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
    for (uint32_t column = 0; column < kHidden; ++column)
      normed[column] = f32(bf16(f32(residual[uint64_t{row} * kHidden + column]) * inverse * queryNorm[column]));
    for (uint32_t output = 0; output < rank; ++output) {
      double sum = 0;
      for (uint32_t column = 0; column < kHidden; ++column)
        sum += double(down[uint64_t{output} * kHidden + column]) * normed[column];
      low[output] = f32(bf16(float(sum)));
    }
    for (uint32_t output = 0; output < rank; ++output)
      low[output] = f32(bf16(float(silu(low[output]))));
    std::vector<float> queryRow(kHidden);
    for (uint32_t column = 0; column < kHidden; ++column) {
      double sum = 0;
      for (uint32_t output = 0; output < rank; ++output)
        sum += double(up[uint64_t{column} * rank + output]) * low[output];
      queryRow[column] = float(sum);
    }
    std::vector<float> mixed(uint64_t{kHidden}, 0.0F);
    for (uint32_t head = 0; head < heads; ++head) {
      std::vector<float> logit(sources);
      for (uint32_t source = 0; source < sources; ++source) {
        const uint32_t slot = table.slots[source];
        double keySquares = 0;
        for (uint32_t column = 0; column < kHidden; ++column) {
          const float value = f32(inserted[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          keySquares += double(value) * value;
        }
        const float keyInverse = float(std::sqrt(kHidden / (keySquares + double(kEpsilon) * kHidden)));
        double dot = 0;
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column) {
          const float banked = f32(inserted[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          const float key = banked * keyInverse * keyNorm[column] +
                            kLoop[uint64_t{table.keys[source]} * kHidden + column];
          dot += double(queryRow[column] + pseudo[uint64_t{site} * kHidden + column]) * key;
        }
        logit[source] = float(dot) * scale +
                        relBias[(uint64_t{site} * heads + head) * keyRows + table.biases[source]];
      }
      const float maximum = *std::max_element(logit.begin(), logit.end());
      std::vector<float> alpha(sources);
      float total = 0;
      for (uint32_t source = 0; source < sources; ++source) {
        alpha[source] = std::exp(logit[source] - maximum);
        total += alpha[source];
      }
      for (uint32_t source = 0; source < sources; ++source)
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column)
          mixed[column] += alpha[source] / total *
                           f32(inserted[uint64_t{table.slots[source]} * rows * kHidden +
                                        uint64_t{row} * kHidden + column]);
    }
    for (uint32_t column = 0; column < kHidden; ++column) {
      const double want = f32(bf16(mixed[column]));
      const double got = f32(chainedRows[uint64_t{row} * kHidden + column]);
      squaresTotal += got == want ? 0 : 1;
      if (std::fabs(got - want) > std::fabs(want) * (1.0 / 32) + 4e-3) {
        std::cout << "  chain mismatch at row " << row << " column " << column << ": got " << got
                  << " want " << want << '\n';
        throw std::logic_error("the chain's route missed the plugin's math");
      }
    }
  }
  check(true, "loopres chain route over " + std::to_string(rows) + " rows, site " + std::to_string(site) +
                  " of " + std::to_string(sources) + " sources (" + std::to_string(squaresTotal) +
                  " values a bf16 step from the folded route's reference)");
}

// The silu of the query's low-rank rows, within a bf16 step of its fp32
// reference: the kernel's fast exponential rounds another way than the
// host's.
void siluTest(MetalBackend &backend, uint32_t rank) {
  std::mt19937 rng(11);
  const uint32_t rows = 7;
  const std::vector<uint16_t> low = bf16s(randoms(rng, uint64_t{rows} * rank, 2.0f));
  std::vector<uint16_t> want(low.size());
  for (size_t index = 0; index < low.size(); ++index) want[index] = bf16(float(silu(f32(low[index]))));
  const MetalBuffer buffer = upload(backend, low);
  {
    CommandGraph graph;
    ops::LoopRes::addSilu(graph, buffer, rows, rank);
    run(backend, graph);
  }
  const std::vector<uint16_t> got = download<uint16_t>(buffer, low.size());
  bool same = true;
  for (size_t index = 0; index < got.size(); ++index)
    if (std::abs(int(got[index]) - int(want[index])) > 1) {
      same = false;
      break;
    }
  check(same, "loopres silu of " + std::to_string(rows) + " rows of " + std::to_string(rank) + " values");
}

// The other shape's adapter, as its checkpoint ships it: a safetensors of the
// authors' tensors, planned and read by the model's own files
// (Qwen3_8LoopFiles, readQwen3_8Loop) at a loop nothing of the family's own
// describes -- then run, its first site's route over the query its loaded
// projections and norms compute, against the plugin's math in fp32.
void syntheticAdapterTest(MetalBackend &backend) {
  const LoopShape shape = kOther;
  const uint32_t sites = shape.sites(), heads = shape.heads, rank = shape.rank,
                 keyRows = shape.keyRows(), loopRows = shape.loopRows(), slots = shape.slots();
  const uint32_t site = 0, rows = 8;
  std::mt19937 rng(29);
  const std::vector<float> normKey = randoms(rng, kHidden, 0.25f);
  const std::vector<float> normQuery = randoms(rng, kHidden, 0.25f);
  std::vector<std::vector<float>> down(sites), up(sites);
  for (uint32_t each = 0; each < sites; ++each) {
    down[each] = randoms(rng, uint64_t{rank} * kHidden, 0.05f);
    up[each] = randoms(rng, uint64_t{kHidden} * rank, 0.05f);
  }
  const std::vector<float> kLoop = randoms(rng, uint64_t{keyRows} * kHidden, 0.05f);
  const std::vector<float> relBias = randoms(rng, uint64_t{sites} * heads * keyRows, 0.75f);
  // Two passes' w_pseudo rows, of which the engine reads the first pass's.
  const std::vector<float> pseudo = randoms(rng, uint64_t{shape.passes} * sites * kHidden, 0.5f);

  // Its safetensors: every tensor BF16, as the authors' release stores them.
  const test::TemporaryDirectory directory("splash-loopres-synthetic");
  {
    std::vector<uint8_t> data;
    std::string header = "{";
    const auto append = [&](const std::string &name, const std::vector<uint64_t> &dimensions,
                            const std::vector<float> &values) {
      if (header.size() > 1) header += ',';
      header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + std::to_string(dimensions[0]);
      for (size_t dimension = 1; dimension < dimensions.size(); ++dimension)
        header += "," + std::to_string(dimensions[dimension]);
      header += "],\"data_offsets\":[" + std::to_string(data.size()) + ",";
      for (const float value : values) {
        const uint16_t bits = bf16(value);
        data.push_back(uint8_t(bits));
        data.push_back(uint8_t(bits >> 8));
      }
      header += std::to_string(data.size()) + "]}";
    };
    append("loopres.norm_key.weight", {kHidden}, normKey);
    append("loopres.norm_query.weight", {kHidden}, normQuery);
    for (uint32_t each = 0; each < sites; ++each) {
      append("loopres.A_q." + std::to_string(each), {rank, kHidden}, down[each]);
      append("loopres.B_q." + std::to_string(each), {kHidden, rank}, up[each]);
    }
    append("loopres.k_loop", {keyRows, kHidden}, kLoop);
    append("loopres.rel_bias", {sites, heads, keyRows}, relBias);
    append("loopres.w_pseudo", {shape.passes, sites, kHidden}, pseudo);
    header += "}";
    std::vector<uint8_t> file(sizeof(uint64_t) + header.size() + data.size());
    const uint64_t length = header.size();
    std::memcpy(file.data(), &length, sizeof(length));
    std::memcpy(file.data() + sizeof(length), header.data(), header.size());
    std::memcpy(file.data() + sizeof(length) + header.size(), data.data(), data.size());
    test::writeFile(directory.path() / "adapter.safetensors", {file.data(), file.size()});
  }

  // Loaded by the engine's own plan and reader, at the manifest's shape.
  const model::Qwen3_8Layout layout = shape.layout();
  model::WeightImages images(backend, "loopres-kernels-synthetic");
  model::Qwen3_8LoopFiles files(backend, images, directory.path(), layout);
  model::WeightFile file = files.open();
  const model::LoopResWeights adapter = model::readQwen3_8Loop(file, files.plan(), layout);
  const model::LoopResPlan &plan = files.plan();
  check(plan.sites == sites && plan.rank == rank && plan.heads == heads && plan.keys == loopRows &&
            plan.keyRows == keyRows,
        "the synthetic adapter's plan is its manifest's shape");
  const std::vector<model::LoopResSources> tables = model::loopResSources(layout);
  const model::LoopResSources &table = tables[site];
  check(adapter.sites.size() == sites && table.count == 1 + shape.superblocks(),
        "the synthetic adapter's sites are its loop's");

  // Every constant it loaded is its tensor's BF16 value, widened: the norms
  // as 1 + w, k_loop's first rows, rel_bias whole and w_pseudo's first pass.
  const auto rounded = [](const std::vector<float> &values, size_t count) {
    std::vector<float> out(count);
    for (size_t index = 0; index < count; ++index) out[index] = f32(bf16(values[index]));
    return out;
  };
  const auto holds = [&](const char *what, const MetalBuffer &buffer, const std::vector<float> &want) {
    const std::vector<float> got = download<float>(buffer, want.size());
    check(got == want, std::string("the synthetic adapter's ") + what);
  };
  {
    std::vector<float> want(kHidden);
    for (uint32_t column = 0; column < kHidden; ++column)
      want[column] = 1.0F + f32(bf16(normKey[column]));
    holds("key norm is 1 + its tensor", adapter.keyNorm.buffer, want);
    for (uint32_t column = 0; column < kHidden; ++column)
      want[column] = 1.0F + f32(bf16(normQuery[column]));
    holds("query norm is 1 + its tensor", adapter.queryNorm.buffer, want);
    holds("k_loop is its tensor's first rows", adapter.kLoop, rounded(kLoop, uint64_t{loopRows} * kHidden));
    holds("rel_bias is its tensor", adapter.relBias, rounded(relBias, uint64_t{sites} * heads * keyRows));
    holds("w_pseudo is its first pass's rows", adapter.pseudo, rounded(pseudo, uint64_t{sites} * kHidden));
    for (uint32_t each = 0; each < sites; ++each) {
      holds(("A_q." + std::to_string(each) + " is its tensor").c_str(),
            adapter.queryDown[each].blocks().segments.front().plane0,
            rounded(down[each], uint64_t{rank} * kHidden));
      holds(("B_q." + std::to_string(each) + " is its tensor").c_str(),
            adapter.queryUp[each].blocks().segments.front().plane0,
            rounded(up[each], uint64_t{kHidden} * rank));
    }
  }

  // Its first site's route over the query its loaded weights compute: the
  // bank's current slot's rows, Gemma-normalized, projected down, silu'd and
  // up again, rounded as the router's kernels round them.
  const float headDimension = float(kHidden) / heads, scale = std::sqrt(1.0F / headDimension);
  const std::vector<uint16_t> bank = bf16s(randoms(rng, uint64_t{slots} * rows * kHidden, 1.5f));
  const std::vector<uint16_t> residual = bf16s(randoms(rng, uint64_t{rows} * kHidden, 1.0f));
  const uint32_t current = table.current();
  std::vector<float> query(uint64_t{rows} * kHidden);
  for (uint32_t row = 0; row < rows; ++row) {
    double squares = 0;
    for (uint32_t column = 0; column < kHidden; ++column) {
      const float value = f32(bank[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column]);
      squares += double(value) * value;
    }
    const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
    std::vector<float> normed(kHidden);
    for (uint32_t column = 0; column < kHidden; ++column)
      normed[column] =
          f32(bank[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column]) * inverse *
          (1.0F + f32(bf16(normQuery[column])));
    std::vector<float> low(rank);
    for (uint32_t output = 0; output < rank; ++output) {
      double sum = 0;
      for (uint32_t column = 0; column < kHidden; ++column)
        sum += double(f32(bf16(down[site][uint64_t{output} * kHidden + column]))) * normed[column];
      low[output] = f32(bf16(float(sum)));
    }
    for (uint32_t output = 0; output < rank; ++output)
      low[output] = f32(bf16(float(silu(low[output]))));
    for (uint32_t column = 0; column < kHidden; ++column) {
      double sum = 0;
      for (uint32_t output = 0; output < rank; ++output)
        sum += double(f32(bf16(up[site][uint64_t{column} * rank + output]))) * low[output];
      query[uint64_t{row} * kHidden + column] = float(sum);
    }
  }
  // The route's reference, as routeTest computes it, over that query.
  std::vector<uint16_t> want(uint64_t{rows} * kHidden);
  for (uint32_t row = 0; row < rows; ++row) {
    std::vector<float> mixed(uint64_t{kHidden}, 0.0F);
    for (uint32_t head = 0; head < heads; ++head) {
      std::vector<float> logit(table.count);
      for (uint32_t source = 0; source < table.count; ++source) {
        const uint32_t slot = table.slots[source];
        double squares = 0;
        for (uint32_t column = 0; column < kHidden; ++column) {
          const float value = f32(bank[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          squares += double(value) * value;
        }
        const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
        double dot = 0;
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column) {
          const float banked = f32(bank[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
          const float key = banked * inverse * (1.0F + f32(bf16(normKey[column]))) +
                            f32(bf16(kLoop[uint64_t{table.keys[source]} * kHidden + column]));
          dot += double(query[uint64_t{row} * kHidden + column] +
                        f32(bf16(pseudo[uint64_t{site} * kHidden + column]))) * key;
        }
        logit[source] =
            float(dot) * scale +
            f32(bf16(relBias[(uint64_t{site} * heads + head) * keyRows + table.biases[source]]));
      }
      const float maximum = *std::max_element(logit.begin(), logit.end());
      std::vector<float> alpha(table.count);
      float total = 0;
      for (uint32_t source = 0; source < table.count; ++source) {
        alpha[source] = std::exp(logit[source] - maximum);
        total += alpha[source];
      }
      for (uint32_t source = 0; source < table.count; ++source)
        for (uint32_t column = head * uint32_t(headDimension);
             column < (head + 1) * uint32_t(headDimension); ++column)
          mixed[column] += alpha[source] / total *
                           f32(bank[uint64_t{table.slots[source]} * rows * kHidden +
                                     uint64_t{row} * kHidden + column]);
    }
    for (uint32_t column = 0; column < kHidden; ++column)
      want[uint64_t{row} * kHidden + column] = bf16(mixed[column]);
  }
  // Run twice: the route over the chain's query rows (a wide step's route),
  // then the folded route a decode step's runs -- the chain, the insert and
  // the mixture one kernel -- over the same adapter's own constants, whose
  // reference is the same math with the entering residual in the bank's
  // current slot.
  std::vector<LoopResSource> bound;
  for (uint32_t source = 0; source < table.count; ++source)
    bound.push_back({table.slots[source], table.keys[source], table.biases[source]});
  MetalBuffer output = upload(backend, residual);
  {
    CommandGraph graph;
    ops::LoopRes::addRoute(graph,
                           {.residual = output, .bank = upload(backend, bank), .query = upload(backend, query),
                            .pseudo = adapter.pseudo, .keyNorm = adapter.keyNorm.buffer,
                            .kLoop = adapter.kLoop, .relBias = adapter.relBias,
                            .sources = upload(backend, bound)},
                           {.hidden = kHidden, .heads = heads, .kLoopRows = loopRows, .keyRows = keyRows,
                            .slots = slots, .sites = sites},
                           rows, site);
    run(backend, graph);
  }
  const std::vector<uint16_t> got = download<uint16_t>(output, uint64_t{rows} * kHidden);
  bool same = true;
  for (size_t index = 0; index < got.size(); ++index)
    if (std::fabs(f32(got[index]) - f32(want[index])) > std::fabs(f32(want[index])) * (1.0 / 64) + 2e-3) {
      same = false;
      break;
    }
  check(same, "the synthetic adapter's first site routes its loaded weights");

  // The folded route: the reference's math over the bank whose current slot
  // holds the entering residual (which the route inserts itself), its chain
  // computed by the kernel from the loaded norms and projections -- the
  // chain over the residual, not the bank's current slot.
  std::vector<float> foldedQuery(uint64_t{rows} * kHidden);
  std::vector<uint16_t> foldedWant(uint64_t{rows} * kHidden);
  {
    for (uint32_t row = 0; row < rows; ++row) {
      double squares = 0;
      for (uint32_t column = 0; column < kHidden; ++column) {
        const float value = f32(residual[uint64_t{row} * kHidden + column]);
        squares += double(value) * value;
      }
      const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
      std::vector<float> normed(kHidden);
      for (uint32_t column = 0; column < kHidden; ++column)
        normed[column] =
            f32(residual[uint64_t{row} * kHidden + column]) * inverse * (1.0F + f32(bf16(normQuery[column])));
      std::vector<float> low(rank);
      for (uint32_t output = 0; output < rank; ++output) {
        double sum = 0;
        for (uint32_t column = 0; column < kHidden; ++column)
          sum += double(f32(bf16(down[site][uint64_t{output} * kHidden + column]))) * normed[column];
        low[output] = f32(bf16(float(sum)));
      }
      for (uint32_t output = 0; output < rank; ++output)
        low[output] = f32(bf16(float(silu(low[output]))));
      for (uint32_t column = 0; column < kHidden; ++column) {
        double sum = 0;
        for (uint32_t output = 0; output < rank; ++output)
          sum += double(f32(bf16(up[site][uint64_t{column} * rank + output]))) * low[output];
        foldedQuery[uint64_t{row} * kHidden + column] = float(sum);
      }
    }
    std::vector<uint16_t> inserted = bank;
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t column = 0; column < kHidden; ++column)
        inserted[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column] =
            residual[uint64_t{row} * kHidden + column];
    for (uint32_t row = 0; row < rows; ++row) {
      std::vector<float> mixed(uint64_t{kHidden}, 0.0F);
      for (uint32_t head = 0; head < heads; ++head) {
        std::vector<float> logit(table.count);
        for (uint32_t source = 0; source < table.count; ++source) {
          const uint32_t slot = table.slots[source];
          double squares = 0;
          for (uint32_t column = 0; column < kHidden; ++column) {
            const float value = f32(inserted[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
            squares += double(value) * value;
          }
          const float inverse = float(std::sqrt(kHidden / (squares + double(kEpsilon) * kHidden)));
          double dot = 0;
          for (uint32_t column = head * uint32_t(headDimension);
               column < (head + 1) * uint32_t(headDimension); ++column) {
            const float banked = f32(inserted[uint64_t{slot} * rows * kHidden + uint64_t{row} * kHidden + column]);
            const float key = banked * inverse * (1.0F + f32(bf16(normKey[column]))) +
                              f32(bf16(kLoop[uint64_t{table.keys[source]} * kHidden + column]));
            dot += double(foldedQuery[uint64_t{row} * kHidden + column] +
                          f32(bf16(pseudo[uint64_t{site} * kHidden + column]))) * key;
          }
          logit[source] =
              float(dot) * scale +
              f32(bf16(relBias[(uint64_t{site} * heads + head) * keyRows + table.biases[source]]));
        }
        const float maximum = *std::max_element(logit.begin(), logit.end());
        std::vector<float> alpha(table.count);
        float total = 0;
        for (uint32_t source = 0; source < table.count; ++source) {
          alpha[source] = std::exp(logit[source] - maximum);
          total += alpha[source];
        }
        for (uint32_t source = 0; source < table.count; ++source)
          for (uint32_t column = head * uint32_t(headDimension);
               column < (head + 1) * uint32_t(headDimension); ++column)
            mixed[column] += alpha[source] / total *
                             f32(inserted[uint64_t{table.slots[source]} * rows * kHidden +
                                          uint64_t{row} * kHidden + column]);
      }
      for (uint32_t column = 0; column < kHidden; ++column)
        foldedWant[uint64_t{row} * kHidden + column] = bf16(mixed[column]);
    }
  }
  {
    MetalBuffer folded = upload(backend, residual);
    MetalBuffer foldedBank;
    {
      CommandGraph graph;
      foldedBank = upload(backend, bank);
      ops::LoopRes::addRoute(graph,
                             {.residual = folded, .bank = foldedBank,
                              .query = upload(backend, std::vector<float>(uint64_t{rows} * kHidden)),
                              .pseudo = adapter.pseudo, .keyNorm = adapter.keyNorm.buffer,
                              .kLoop = adapter.kLoop, .relBias = adapter.relBias,
                              .sources = upload(backend, bound), .queryNorm = adapter.queryNorm.buffer,
                              .down = adapter.queryDown[site].blocks().segments.front().plane0,
                              .up = adapter.queryUp[site].blocks().segments.front().plane0,
                              .insert = current, .fold = true},
                             {.hidden = kHidden, .heads = heads, .kLoopRows = loopRows, .keyRows = keyRows,
                              .slots = slots, .sites = sites, .rank = rank},
                             rows, site);
      run(backend, graph);
    }
    const std::vector<uint16_t> foldedGot = download<uint16_t>(folded, uint64_t{rows} * kHidden);
    bool foldedSame = true;
    uint64_t foldedMismatches = 0;
    for (size_t index = 0; index < foldedGot.size(); ++index)
      // The folded chain's host reference rounds another way at a bf16
      // boundary (foldTest's comment), a step the mixture's weights carry.
      if (std::fabs(f32(foldedGot[index]) - f32(foldedWant[index])) >
          std::fabs(f32(foldedWant[index])) * (1.0 / 32) + 4e-3) {
        if (foldedMismatches < 3)
          std::cout << "  fold mismatch at " << index << " (row " << index / kHidden << "): got "
                    << f32(foldedGot[index]) << " want " << f32(foldedWant[index]) << '\n';
        ++foldedMismatches;
        foldedSame = false;
      }
    if (foldedMismatches) std::cout << "  " << foldedMismatches << " fold mismatching values\n";
    check(foldedSame, "the synthetic adapter's first site folds its loaded chain");
    const std::vector<uint16_t> bankAfter = download<uint16_t>(foldedBank, uint64_t{slots} * rows * kHidden);
    bool insertSame = true;
    for (uint32_t row = 0; row < rows && insertSame; ++row)
      for (uint32_t column = 0; column < kHidden; ++column)
        if (bankAfter[uint64_t{current} * rows * kHidden + uint64_t{row} * kHidden + column] !=
            residual[uint64_t{row} * kHidden + column]) {
          insertSame = false;
          break;
        }
    check(insertSame, "the synthetic adapter's folded route inserts its residual");
  }
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::runtime_error("usage: loopres-kernels METALLIB");
      MetalBackend backend(argv[1]);
      // Both shapes' first site and exit, over a decode row, a verify step's
      // rows and a prefill's: the family's 9 and 17 sources, the other
      // shape's 5 and 9.
      for (const uint32_t rows : {1u, 8u, 64u}) {
        routeTest(backend, kFamily, rows, 0, 1 + kFamily.superblocks(), 3);
        routeTest(backend, kFamily, rows, kFamily.sites() - 1, kFamily.slots(), 5);
        routeTest(backend, kOther, rows, 0, 1 + kOther.superblocks(), 3);
        routeTest(backend, kOther, rows, kOther.sites() - 1, kOther.slots(), 5);
        foldTest(backend, kFamily, rows, 0, 1 + kFamily.superblocks(), 7);
        foldTest(backend, kOther, rows, kOther.sites() - 1, kOther.slots(), 9);
      }
      // The chain apart against the folded route, over every decode row class
      // (1..8) and the 16-row tree: the paths a step's width picks between.
      for (const uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
        chainTest(backend, kFamily, rows, 0, 1 + kFamily.superblocks(), 13);
        chainTest(backend, kFamily, rows, kFamily.sites() - 1, kFamily.slots(), 17);
      }
      siluTest(backend, kFamily.rank);
      siluTest(backend, kOther.rank);
      // The other shape's adapter, as its checkpoint ships it, loads through
      // the model's own files and runs its first site's route.
      syntheticAdapterTest(backend);
      // Each buffer the kernels reach, at its extent and one element short:
      // the exit site's folded route, which reaches every row of them.
      const uint32_t rows = 3;
      const uint64_t rowBytes = uint64_t{rows} * kHidden, bankBytes = uint64_t{kFamily.slots()} * rowBytes;
      splash::test::requireExtents(
          backend,
          Extents{{0, rowBytes * 2, 2, "LoopRes residual"},
           {1, bankBytes * 2, 2, "LoopRes bank"},
           {2, rowBytes * 4, 4, "LoopRes query"},
           {3, uint64_t{kFamily.sites()} * kHidden * 4, 4, "LoopRes w_pseudo"},
           {4, uint64_t{kHidden} * 4, 4, "LoopRes key norm"},
           {5, uint64_t{kFamily.loopRows()} * kHidden * 4, 4, "LoopRes k_loop"},
           {6, uint64_t{kFamily.sites()} * kFamily.heads * kFamily.keyRows() * 4, 4, "LoopRes rel_bias"},
           {7, uint64_t{kHidden} * 4, 4, "LoopRes query norm"},
           {8, uint64_t{kFamily.rank} * kHidden * 4, 4, "LoopRes query down"},
           {9, uint64_t{kHidden} * kFamily.rank * 4, 4, "LoopRes query up"}},
          [&](CommandGraph &graph, const std::vector<MetalBuffer> &b) {
            ops::LoopRes::addRoute(graph,
                                   {b[0], b[1], b[2], b[3], b[4], b[5], b[6],
                                    upload(backend, std::vector<LoopResSource>(kFamily.slots())),
                                    b[7], b[8], b[9], 0, true},
                                   {.hidden = kHidden, .heads = kFamily.heads, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites(), .rank = kFamily.rank},
                                   rows, kFamily.sites() - 1);
          });
      splash::test::requireExtents(
          backend, Extents{{0, uint64_t{rows} * kOther.rank * 2, 2, "LoopRes low-rank rows"}},
          [&](CommandGraph &graph, const std::vector<MetalBuffer> &b) {
            ops::LoopRes::addSilu(graph, b[0], rows, kOther.rank);
          });
      // No route kernel for another shape, and no site past the adapter's.
      CommandGraph refused;
      const MetalBuffer absent;
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent, absent, absent, absent,
                                    LOOP_RES_NO_SLOT, false},
                                   {.hidden = kHidden, .heads = 4, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites()},
                                   rows, 0);
          },
          "no LoopRes route kernel", "a route of a shape no kernel is compiled for was encoded");
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent, absent, absent, absent,
                                    LOOP_RES_NO_SLOT, false},
                                   {.hidden = kHidden, .heads = kFamily.heads, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites()},
                                   rows, kFamily.sites());
          },
          "invalid LoopRes route", "a route of a site past the adapter's was encoded");
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent, absent, absent, absent,
                                    LOOP_RES_NO_SLOT, false},
                                   {.hidden = kHidden, .heads = kFamily.heads, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites()},
                                   rows, 0);
          },
          "reads no sources", "a route of a site whose table holds no sources was encoded");
      // A folded route without a rank, an insert past the bank's slots, and
      // a rank no whole simdgroup of the kernel's serves.
      const MetalBuffer oneSource = upload(backend, std::vector<LoopResSource>(1));
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, oneSource, absent,
                                    absent, absent, 0, true},
                                   {.hidden = kHidden, .heads = kFamily.heads, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites()},
                                   rows, 0);
          },
          "names no query rank", "a folded route without a query rank was encoded");
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, oneSource, absent,
                                    absent, absent, kFamily.slots(), false},
                                   {.hidden = kHidden, .heads = kFamily.heads, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites()},
                                   rows, 0);
          },
          "a bank slot it does not hold", "a route filling a slot past its bank's was encoded");
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent, absent,
                                    absent, absent, 0, true},
                                   {.hidden = kHidden, .heads = kFamily.heads, .kLoopRows = kFamily.loopRows(),
                                    .keyRows = kFamily.keyRows(), .slots = kFamily.slots(),
                                    .sites = kFamily.sites(), .rank = 2 * LOOP_RES_MAXIMUM_RANK + 8},
                                   rows, 0);
          },
          "rank must be", "a route of a rank past the kernels' bound was encoded");
      check(refused.empty(), "loopres buffers at their extents, and unsupported shapes refused");
      std::cout << (failures ? "loopres-kernels: FAIL\n" : "loopres-kernels: PASS\n");
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cout << "loopres-kernels: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

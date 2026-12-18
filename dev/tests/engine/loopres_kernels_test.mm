// A LoopRes router's kernels (kernels/shared/loopres.metal) through
// ops::LoopRes, against fp32 CPU references of the router the authors'
// plugin runs (out/loopres_oracle.py's math, which the round's golden
// tensors pin): the silu of a step's low-rank query rows, and the route of a
// site, which replaces the residual rows entering it with their per-head
// softmax mixture of the bank's raw slots, the sources' Gemma-normalized
// keys and k_loop rows scaled and rel_bias biased -- at the dense
// Qwen3.8-27B family's shape, a site of 9 sources (its first) and the exit's
// 17, over 1 to 64 rows; each buffer the kernels reach, at its extent and
// one element short; and the refusal of shapes no route kernel is compiled
// for and of sites past the adapter's.
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/model/Qwen3_8.hpp"
#include "../../../runtime/model/Qwen3_8Loop.hpp"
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

// The dense family's shape: the router's heads, k_loop's rows, the bank's
// slots and the sites its rel_bias holds, of the loop its adapter runs
// (16 to 48 twice, in superblocks of the family's attention period).
constexpr uint32_t kSuperblocks = (48 - 16) / 4, kHidden = model::Qwen3_8Layout{}.hiddenSize, kHeads = 8,
                   kKeyRows = 25, kSlots = 1 + 2 * kSuperblocks,
                   kLoopRows = kSlots, // the rows the sites' tables name, the image's
                   kSites = kSuperblocks + 1, kRank = model::kLoopResQueryRank;
constexpr float kEpsilon = 1e-6F;

// The site's sources the model's adapter derives (model/Qwen3_8Loop.cpp's
// loopResSources at the family's loop): a site's first 9 and the exit's 17.
std::vector<model::LoopResSources> tablesOf(const model::Qwen3_8Layout &layout) {
  return model::loopResSources(layout.withLoop(16, 48, 2));
}

// The route's rows of `source` sources over `rows` rows, as the kernel runs
// them: every buffer random, its reference the plugin's math in fp32.
void routeTest(MetalBackend &backend, uint32_t rows, uint32_t site, uint32_t sources, uint32_t seed) {
  const model::Qwen3_8Layout layout = model::Qwen3_8Layout{}.withLoop(16, 48, 2);
  const std::vector<model::LoopResSources> tables = tablesOf(layout);
  const model::LoopResSources &table = tables[site];
  if (table.count != sources)
    throw std::logic_error("the site's sources are not the table's: " + std::to_string(table.count) +
                           " vs " + std::to_string(sources) + " at site " + std::to_string(site));
  std::mt19937 rng(seed);
  const float headDimension = float(kHidden) / kHeads, scale = std::sqrt(1.0F / headDimension);
  const std::vector<uint16_t> bank = bf16s(randoms(rng, uint64_t{kSlots} * rows * kHidden, 1.5f));
  const std::vector<float> query = randoms(rng, uint64_t{rows} * kHidden, 0.5f);
  const std::vector<float> pseudo = randoms(rng, uint64_t{kSites} * kHidden, 0.5f);
  const std::vector<float> keyNorm = randoms(rng, kHidden, 0.25f);
  const std::vector<float> kLoop = randoms(rng, uint64_t{kLoopRows} * kHidden, 0.05f);
  const std::vector<float> relBias = randoms(rng, uint64_t{kSites} * kHeads * kKeyRows, 0.75f);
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
    for (uint32_t head = 0; head < kHeads; ++head) {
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
                        relBias[(uint64_t{site} * kHeads + head) * kKeyRows + table.biases[source]];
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
                           {.hidden = kHidden, .heads = kHeads, .kLoopRows = kLoopRows, .keyRows = kKeyRows, .slots = kSlots,
                            .sites = kSites},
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

// The silu of the query's low-rank rows, within a bf16 step of its fp32
// reference: the kernel's fast exponential rounds another way than the
// host's.
void siluTest(MetalBackend &backend) {
  std::mt19937 rng(11);
  const uint32_t rows = 7;
  const std::vector<uint16_t> low = bf16s(randoms(rng, uint64_t{rows} * kRank, 2.0f));
  std::vector<uint16_t> want(low.size());
  for (size_t index = 0; index < low.size(); ++index) want[index] = bf16(float(silu(f32(low[index]))));
  const MetalBuffer buffer = upload(backend, low);
  {
    CommandGraph graph;
    ops::LoopRes::addSilu(graph, buffer, rows, kRank);
    run(backend, graph);
  }
  const std::vector<uint16_t> got = download<uint16_t>(buffer, low.size());
  bool same = true;
  for (size_t index = 0; index < got.size(); ++index)
    if (std::abs(int(got[index]) - int(want[index])) > 1) {
      same = false;
      break;
    }
  check(same, "loopres silu of " + std::to_string(rows) + " rows of " + std::to_string(kRank) + " values");
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::runtime_error("usage: loopres-kernels METALLIB");
      MetalBackend backend(argv[1]);
      // The first site's 9 sources and the exit's 17, over a decode row,
      // a verify step's rows and a prefill's.
      for (const uint32_t rows : {1u, 8u, 64u}) {
        routeTest(backend, rows, 0, 9, 3);
        routeTest(backend, rows, kSites - 1, kSlots, 5);
      }
      siluTest(backend);
      // Each buffer the kernels reach, at its extent and one element short:
      // the exit site's route, which reaches every row of them.
      const uint32_t rows = 3;
      const uint64_t rowBytes = uint64_t{rows} * kHidden, bankBytes = uint64_t{kSlots} * rowBytes;
      splash::test::requireExtents(
          backend,
          Extents{{0, rowBytes * 2, 2, "LoopRes residual"},
           {1, bankBytes * 2, 2, "LoopRes bank"},
           {2, rowBytes * 4, 4, "LoopRes query"},
           {3, uint64_t{kSites} * kHidden * 4, 4, "LoopRes w_pseudo"},
           {4, uint64_t{kHidden} * 4, 4, "LoopRes key norm"},
           {5, uint64_t{kLoopRows} * kHidden * 4, 4, "LoopRes k_loop"},
           {6, uint64_t{kSites} * kHeads * kKeyRows * 4, 4, "LoopRes rel_bias"}},
          [&](CommandGraph &graph, const std::vector<MetalBuffer> &b) {
            ops::LoopRes::addRoute(graph,
                                   {b[0], b[1], b[2], b[3], b[4], b[5], b[6],
                                    upload(backend, std::vector<LoopResSource>(kSlots))},
                                   {.hidden = kHidden, .heads = kHeads, .kLoopRows = kLoopRows, .keyRows = kKeyRows, .slots = kSlots,
                                    .sites = kSites},
                                   rows, kSites - 1);
          });
      splash::test::requireExtents(
          backend, Extents{{0, uint64_t{rows} * kRank * 2, 2, "LoopRes low-rank rows"}},
          [&](CommandGraph &graph, const std::vector<MetalBuffer> &b) {
            ops::LoopRes::addSilu(graph, b[0], rows, kRank);
          });
      // No route kernel for another shape, and no site past the adapter's.
      CommandGraph refused;
      const MetalBuffer absent;
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent},
                                   {.hidden = kHidden, .heads = 4, .kLoopRows = kLoopRows, .keyRows = kKeyRows, .slots = kSlots,
                                    .sites = kSites},
                                   rows, 0);
          },
          "no LoopRes route kernel", "a route of a shape no kernel is compiled for was encoded");
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent},
                                   {.hidden = kHidden, .heads = kHeads, .kLoopRows = kLoopRows, .keyRows = kKeyRows, .slots = kSlots,
                                    .sites = kSites},
                                   rows, kSites);
          },
          "invalid LoopRes route", "a route of a site past the adapter's was encoded");
      splash::test::rejects(
          [&] {
            ops::LoopRes::addRoute(refused,
                                   {absent, absent, absent, absent, absent, absent, absent, absent},
                                   {.hidden = kHidden, .heads = kHeads, .kLoopRows = kLoopRows, .keyRows = kKeyRows, .slots = kSlots,
                                    .sites = kSites},
                                   rows, 0);
          },
          "reads no sources", "a route of a site whose table holds no sources was encoded");
      check(refused.empty(), "loopres buffers at their extents, and unsupported shapes refused");
      std::cout << (failures ? "loopres-kernels: FAIL\n" : "loopres-kernels: PASS\n");
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cout << "loopres-kernels: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}

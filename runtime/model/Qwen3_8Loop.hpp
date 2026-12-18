#pragma once

// A LoopRes adapter of the dense Qwen3.8-27B target, as Sabi-Noema-1.5 ships
// it: a folder of adapter_config.json, whose manifest withLoopResAdapter
// (model/ModelDescriptor.mm) reads into the layout's loop, and
// adapter.safetensors, the router's weights. The loop's layers run in
// superblocks of the family's attention period; at the entry of each
// superblock of every pass after the first, and at the loop's exit, the
// router replaces the residual with a softmax mixture over a bank of earlier
// residuals (kernels/shared/loopres.metal):
//  - the bank, one slot per source, each stored raw bf16: the prelude's
//    output (slot 0), each pass-1 superblock's output, each pass-2
//    superblock's routed output; the route kernel computes each source's
//    Gemma RMSNorm from the bank as it reads it;
//  - the route: q = w_pseudo[pass] + B_q(silu(A_q(RMSNorm_q(h)))), h the
//    residual entering the site; per head, logits over the site's sources
//    (q . (norm(bank) + k_loop) * head_dim^-0.5 + rel_bias), softmax, and the
//    mixture of the raw bank values, fp32, stored bf16.
// The math is tested in the round's oracle (out/loopres_oracle.py, whose
// tests pin the source tables); the weights load as one image,
// loop/adapter.bin.

#include "metal/MetalBackend.hpp"
#include "metal/abi/LoopRes.h"
#include "model/GgufImage.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace splash::model {

struct Qwen3_8Layout;

// The adapter's files in a folder: its manifest and weights (server/loopres.py
// checks the same values before the engine starts).
inline constexpr std::string_view kLoopResManifest = "adapter_config.json";
inline constexpr std::string_view kLoopResWeights = "adapter.safetensors";

// The most sources a site reads, the bound the route kernel's logits scratch
// and the sites' tables take (metal/abi/LoopRes.h's
// LOOP_RES_MAXIMUM_SOURCES). A loop needs the prelude's output, a superblock
// of every pass before at its window, and this pass's earlier ones -- 1 +
// passes * superblocks at the most, of the loop's span in the family's
// attention period; a loop whose sites need more is refused at plan time,
// naming what its manifest asks for.
inline constexpr uint32_t kLoopResMaximumSources = 33;
static_assert(kLoopResMaximumSources == LOOP_RES_MAXIMUM_SOURCES,
              "the bank's bound is the route kernel's");

// One site's sources in mixture order (the prelude, the pass before's
// superblocks, this pass's earlier superblocks; the current residual last):
// the bank slot each reads, the k_loop row and rel_bias column each adds.
struct LoopResSources final {
  uint32_t count = 0;
  uint32_t slots[kLoopResMaximumSources] = {};
  uint32_t keys[kLoopResMaximumSources] = {};
  uint32_t biases[kLoopResMaximumSources] = {};
  // The bank slot of the residual entering the site (h_curr): the source the
  // query reads. Equals slots[count - 1].
  [[nodiscard]] uint32_t current() const noexcept { return slots[count - 1]; }
};

// What the adapter's image holds, derived from its loop and its weights at
// plan time: the site count, the query's low rank its manifest names, the
// heads its rel_bias names, the k_loop rows it holds -- the prelude's and
// every pass's superblocks' -- and the rows of each site's rel_bias, whose
// columns agree with its safetensors' k_loop.
struct LoopResPlan final {
  uint32_t sites = 0;
  uint32_t rank = 0;
  uint32_t heads = 0;
  uint32_t keys = 0;
  uint32_t keyRows = 0;
};

struct LoopResWeights final {
  ops::NormWeights keyNorm;   // Gemma 1 + w, of the bank's insert.
  ops::NormWeights queryNorm; // Gemma 1 + w, of the route's query.
  // The low-rank query per site: A_q [rank][hidden], B_q [hidden][rank], F32,
  // one of each for each of the loop's sites, in order.
  std::vector<ops::Projection> queryDown;
  std::vector<ops::Projection> queryUp;
  // k_loop [keyRows][hidden] and rel_bias [sites][heads][keyRows], F32, as
  // the safetensors stores them; w_pseudo's first pass's row per site, F32.
  // The route kernel reads the source's row and column through the site's
  // table.
  metal::MetalBuffer kLoop;
  metal::MetalBuffer relBias;
  metal::MetalBuffer pseudo;
  // The sites' source tables, in mixture order, and the plan's constants.
  std::vector<LoopResSources> sites;
  LoopResPlan plan;
};

// The adapter in `directory` for a looped `layout`, planned once; its image
// is written into `images` when opened.
class Qwen3_8LoopFiles final {
public:
  Qwen3_8LoopFiles(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                   const Qwen3_8Layout &layout);
  [[nodiscard]] WeightFile open();
  // What the adapter's image holds (readQwen3_8Loop).
  [[nodiscard]] const LoopResPlan &plan() const noexcept { return plan_; }

private:
  struct Planned final {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    gguf::Image image;
  };
  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
  LoopResPlan plan_;
};

// The weights of the adapter's opened image, in the order planned.
[[nodiscard]] LoopResWeights readQwen3_8Loop(WeightFile &file, const LoopResPlan &plan,
                                              const Qwen3_8Layout &layout);
// The bytes of the adapter's image (ModelSizing).
[[nodiscard]] uint64_t qwen3_8LoopImageBytes(const std::filesystem::path &directory, const Qwen3_8Layout &layout);
// The sites' source tables of a loop of `layout` (LoopResWeights::sites):
// each site's sources in mixture order, the current residual last.
[[nodiscard]] std::vector<LoopResSources> loopResSources(const Qwen3_8Layout &layout);
// The bank's slots of a loop of `layout`, which its sites' sources read: the
// prelude's output and every pass's superblocks' output.
[[nodiscard]] uint32_t loopResBankSlots(const Qwen3_8Layout &layout);

} // namespace splash::model

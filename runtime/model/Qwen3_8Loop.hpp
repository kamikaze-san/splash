#pragma once

// A LoopRes adapter of the dense Qwen3.8-27B target, as Sabi-Noema-1.5 ships
// it: a folder of adapter_config.json, whose manifest withLoopResAdapter
// (model/ModelDescriptor.mm) reads into the layout's loop, and
// adapter.safetensors, the router's weights. The loop's layers run in
// superblocks of the family's attention period; at the entry of each
// superblock of every pass after the first, and at the loop's exit, the
// router replaces the residual with a softmax mixture over a bank of earlier
// residuals (kernels/shared/loopres.metal):
//  - the bank, one slot per source: the prelude's output (slot 0), each
//    pass-1 superblock's output, each pass-2 superblock's routed output,
//    each stored raw bf16 beside its Gemma RMSNorm in fp32 (normBank),
//    computed once as it is inserted;
//  - the route: q = w_pseudo[pass] + B_q(silu(A_q(RMSNorm_q(h)))), h the
//    residual entering the site; per head, logits over the site's sources
//    (q . (normBank + k_loop) * head_dim^-0.5 + rel_bias), softmax, and the
//    mixture of the raw bank values, fp32, stored bf16.
// The math is tested in the round's oracle (out/loopres_oracle.py, whose
// tests pin the source tables); the weights load as one image,
// loop/adapter.bin.

#include "metal/MetalBackend.hpp"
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

// The router's constants: the query's low rank (a whole group of the float
// kernels' 8) and the most sources a site reads — the prelude, every earlier
// pass's superblocks and this pass's own — of the loops the engine serves:
// two passes and a window of two, over at most the target's layers in
// superblocks of its attention period.
inline constexpr uint32_t kLoopResQueryRank = 128;
inline constexpr uint32_t kLoopResMaximumSources = 1 + 2 * (64 / 4);

// One site's sources in mixture order (the prelude, every earlier pass's
// superblocks, this pass's earlier superblocks; the current residual last):
// the bank slot each reads, the k_loop row and rel_bias column each adds.
struct LoopResSources final {
  uint32_t count = 0;
  uint32_t slots[kLoopResMaximumSources] = {};
  uint32_t keyRows[kLoopResMaximumSources] = {};
  uint32_t biasColumns[kLoopResMaximumSources] = {};
  // The bank slot of the residual entering the site (h_curr): the source the
  // query reads. Equals slots[count - 1].
  [[nodiscard]] uint32_t current() const noexcept { return slots[count - 1]; }
};

struct LoopResWeights final {
  ops::NormWeights keyNorm;   // Gemma 1 + w, of the bank's insert.
  ops::NormWeights queryNorm; // Gemma 1 + w, of the route's query.
  // The low-rank query per site: A_q [rank][hidden], B_q [hidden][rank], F32,
  // one of each for each of the loop's sites, in order.
  std::vector<ops::Projection> queryDown;
  std::vector<ops::Projection> queryUp;
  // k_loop [rows][hidden] and rel_bias [sites][heads][rows], F32, as the
  // safetensors stores them; w_pseudo [passes][sites][hidden], F32. The route
  // kernel reads the source's row and column through the site's table.
  metal::MetalBuffer kLoop;
  metal::MetalBuffer relBias;
  metal::MetalBuffer pseudo;
  // The sites' source tables, in mixture order.
  std::vector<LoopResSources> sites;
  // The layout's loop; the target's steps read the tables through it.
  uint32_t passes = 2;
  uint32_t heads = 8;
  uint32_t window = 2;
};

// The adapter in `directory` for a looped `layout`, planned once; its image
// is written into `images` when opened.
class Qwen3_8LoopFiles final {
public:
  Qwen3_8LoopFiles(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                   const Qwen3_8Layout &layout);
  [[nodiscard]] WeightFile open();

private:
  struct Planned final {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    gguf::Image image;
  };
  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
};

// The weights of the adapter's opened image, in the order planned.
[[nodiscard]] LoopResWeights readQwen3_8Loop(WeightFile &file, const Qwen3_8Layout &layout);
// The bytes of the adapter's image (ModelSizing).
[[nodiscard]] uint64_t qwen3_8LoopImageBytes(const std::filesystem::path &directory, const Qwen3_8Layout &layout);
// The sites' source tables of a loop of `layout` (LoopResWeights::sites):
// each site's sources in mixture order, the current residual last.
[[nodiscard]] std::vector<LoopResSources> loopResSources(const Qwen3_8Layout &layout);

} // namespace splash::model

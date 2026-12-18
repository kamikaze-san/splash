#pragma once

#include "LayerLoop.hpp"
#include "Qwen3_8Loop.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "GgufTarget.hpp"
#include "SafetensorsTarget.hpp"
#include "metal/abi/RoPE.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <string_view>

namespace splash::model {

struct Qwen3_8Layout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture; a safetensors
  // checkpoint of it loads too.
  static constexpr std::string_view modelType = "qwen3_5_text";
  static constexpr std::string_view ggufArchitecture = "qwen35";

  // A LoopRes adapter's loop (model/Qwen3_8Loop.hpp, withLoopResAdapter):
  // layers loopFirstLayer to loopEndLayer - 1 run loopPasses times a token,
  // in superblocks of fullAttentionPeriod layers, and at the entry of each
  // superblock of every pass after the first, and at the loop's exit, a
  // router replaces the residual with a mixture of the residuals before it.
  // Without one a single pass, whose `layers` are its weight layers; with
  // one, `layers` are its layer applications (loop()), which the runtime's
  // KV and state follow, while its weights load as weightLayout()'s.
  uint32_t loopFirstLayer = 0;
  uint32_t loopEndLayer = 0;
  uint32_t loopPasses = 1;
  // The router the loop's adapter runs between its applications, of the
  // adapter's manifest: its query's low rank and the heads its routes mix
  // over, which the layout's steps size their scratch by and its plan checks
  // its weights against. Without a loop both are none.
  uint32_t loopQueryRank = 0;
  uint32_t loopHeads = 0;

  // Qwen3.8-27B's, its first family (kFamilies).
  constexpr Qwen3_8Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 64,
                          .hiddenSize = 5120,
                          .vocabularySize = 248320,
                          .packedGdnWidth = 16640,
                          .packedFullWidth = 14336,
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 48,
                          .gdnHeadDimension = 128,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 4,
                          .attentionHeadDimension = 256,
                          .attentionNormMean = 1.491F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248070,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 17408},
                         "Qwen3.8-27B"} {}
  bool operator==(const Qwen3_8Layout &) const = default;

  [[nodiscard]] constexpr bool looped() const noexcept { return loopPasses > 1; }
  [[nodiscard]] constexpr uint32_t weightLayers() const noexcept {
    return layers - (loopPasses - 1) * (loopEndLayer - loopFirstLayer);
  }
  [[nodiscard]] constexpr LayerLoop loop() const noexcept {
    return {weightLayers(), loopFirstLayer, loopEndLayer, loopPasses};
  }
  // Whether a loop of layers first to end - 1 over `passes` passes fits a
  // layout without one: whole periods of its attention layers, so that every
  // application attends as its weight layer does, and at least two passes.
  // A LoopRes adapter runs its mixers at the superblocks its
  // fullAttentionPeriod bounds, which the span's whole periods give.
  [[nodiscard]] constexpr bool loopFits(uint32_t first, uint32_t end, uint32_t passes) const noexcept {
    return !looped() && passes >= 2 && first < end && end <= layers && fullAttentionPeriod &&
           (end - first) % fullAttentionPeriod == 0;
  }
  // The layout of a loop of layers first to end - 1 over `passes` passes whose
  // adapter routes with `queryRank` low-rank query rows a head's `heads` of
  // them: the router's shape the manifest names, which nothing else holds.
  [[nodiscard]] constexpr Qwen3_8Layout withLoop(uint32_t first, uint32_t end, uint32_t passes,
                                                 uint32_t queryRank, uint32_t heads) const noexcept {
    Qwen3_8Layout looped = *this;
    looped.layers = layers + (passes - 1) * (end - first);
    looped.loopFirstLayer = first;
    looped.loopEndLayer = end;
    looped.loopPasses = passes;
    looped.loopQueryRank = queryRank;
    looped.loopHeads = heads;
    return looped;
  }
  // The layout its weights load as: its own without the loop.
  [[nodiscard]] constexpr Qwen3_8Layout weightLayout() const noexcept {
    Qwen3_8Layout base = *this;
    base.layers = weightLayers();
    base.loopFirstLayer = base.loopEndLayer = 0;
    base.loopPasses = 1;
    base.loopQueryRank = base.loopHeads = 0;
    return base;
  }
};

struct Qwen3_8LayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
};

// Its every layer's FFN is dense (QwenTarget.hpp's qwenMoeBlock).
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Qwen3_8LayerWeights &layer) noexcept;

using Qwen3_8WeightsBase = QwenTargetWeights<Qwen3_8Layout, Qwen3_8LayerWeights>;

// A loop's later passes' weights (model/Qwen3_8PassWeights.hpp): the loop's
// own weight layers, first to end - 1, read from the folder its adapter's
// manifest names, in any quantisation the engine loads. Every pass after the
// first binds these instead of the target's own layers of the same weight
// layers; the first pass and the layers outside the loop never do.
struct Qwen3_8PassWeights final {
  std::vector<Qwen3_8LayerWeights> layers;
};

// Its weights, with a LoopRes adapter's when its layout is looped
// (model/Qwen3_8Loop.hpp): the router its steps run between the loop's
// applications.
struct Qwen3_8Weights final : Qwen3_8WeightsBase {
  std::optional<LoopResWeights> loop;
  std::optional<Qwen3_8PassWeights> passWeights;
};

class Qwen3_8PassWeightsFiles;

[[nodiscard]] Qwen3_8Weights
loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                   const QwenTargetFiles &files, Qwen3_8LoopFiles *adapter = nullptr,
                   Qwen3_8PassWeightsFiles *passWeights = nullptr);

// Its GGUF and checkpoint plans: its weight layers' (weightLayout()), whatever
// loop an adapter runs over them.
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Qwen3_8Layout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Qwen3_8Layout &layout);

// The weights an application of `weights`' looped layout runs: its target's
// own layer of the first pass and of the layers outside the loop, its pass
// weights' copy of the same weight layer of every pass after the first
// (out/PER_PASS_WEIGHTS.md). A loop without pass weights runs every pass
// over the target's own layer structs. Throws where a later pass has no
// copy of its layer.
[[nodiscard]] const Qwen3_8LayerWeights *loopApplicationWeights(const Qwen3_8Weights &weights,
                                                                 uint32_t application);

// The dense family's target (makeQwenTarget), whose layout a LoopRes adapter
// loops, and the step scratch a target of the layout keeps itself: a looped
// one's bank (model/Qwen3_8Loop.hpp).
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_8Weights &weights,
                                                          const QwenTargetGeometry &geometry,
                                                          metal::MetalBackend &backend,
                                                          const ops::ExecutionPlans &operators,
                                                          uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen3_8Layout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);

} // namespace splash::model

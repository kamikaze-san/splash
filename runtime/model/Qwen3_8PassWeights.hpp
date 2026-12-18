#pragma once

// A LoopRes loop's later passes' weights (out/PER_PASS_WEIGHTS.md): the
// folder its adapter's manifest names (loopres_pass_weights), an MLX-style
// safetensors checkpoint of the loop's own weight layers alone — first to
// end - 1 — in any quantisation the engine loads. The images plan against
// the target's own weight layout (weightLayout()), the same per-layer
// sections the target's whole plan walks (safetensors::planLayerImages), so
// a copy of other shapes, or of other layers, is refused naming its tensor.
// loadQwen3_8Weights binds every pass after the first to these layer
// structs; the first pass and the layers outside the loop never touch them.

#include "metal/MetalBackend.hpp"
#include "model/GgufImage.hpp"
#include "model/Qwen3_8.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace splash::model {

// The pass weights in `directory`, planned once for a looped `layout`; its
// images are written into `images` as they open, a loop layer's by
// layer(weightLayer).
class Qwen3_8PassWeightsFiles final {
public:
  Qwen3_8PassWeightsFiles(metal::MetalBackend &backend, WeightImages &images,
                          const std::filesystem::path &directory, const Qwen3_8Layout &layout);
  // The image of the loop's weight layer `weightLayer`, first to end - 1.
  [[nodiscard]] WeightFile layer(uint32_t weightLayer);
  // Whether its images hold F32 norms (safetensors::float32Norms), the
  // reader's format takes.
  [[nodiscard]] bool float32Norms() const noexcept { return float32Norms_; }

private:
  // The checkpoint and its images, which the writers share.
  struct Planned final {
    explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
    SafetensorsCheckpoint checkpoint;
    std::vector<gguf::Image> images;
  };
  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
  uint32_t first_ = 0;
  bool float32Norms_ = false;
};

// The loop's weight layers' weights, in the order planned (first to
// end - 1), their file records appended to `records` (the weights'
// fingerprint), so a cache made without the copy, or with another, is not
// reused.
[[nodiscard]] Qwen3_8PassWeights readQwen3_8PassWeights(Qwen3_8PassWeightsFiles &files,
                                                        const Qwen3_8Layout &layout,
                                                        std::vector<WeightFileRecord> &records);
// The bytes of the copy's images, planned against the layout, nothing
// opened (ModelSizing).
[[nodiscard]] uint64_t qwen3_8PassWeightsImageBytes(const std::filesystem::path &directory,
                                                   const Qwen3_8Layout &layout);

} // namespace splash::model

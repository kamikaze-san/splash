#include "model/Qwen3_8PassWeights.hpp"

#include "model/GgufPreparation.hpp"
#include "model/SafetensorsImage.hpp"

namespace splash::model {

Qwen3_8PassWeightsFiles::Qwen3_8PassWeightsFiles(metal::MetalBackend &backend, WeightImages &images,
                                                 const std::filesystem::path &directory,
                                                 const Qwen3_8Layout &layout)
    : backend_(backend), images_(images), planned_(std::make_shared<Planned>(directory)) {
  const LayerLoop loop = layout.loop();
  if (!layout.looped())
    throw WeightStoreError("a loop's later passes' weights load for a looped layout alone");
  // The copy holds the loop's weight layers of the target's own layout: the
  // same shapes its images hold, the same attention its layers run.
  const Qwen3_8Layout weights = layout.weightLayout();
  first_ = loop.first;
  const safetensors::NormStorage norms =
      safetensors::normStorage(planned_->checkpoint, weights, loop.first, loop.loopLayers());
  planned_->images = safetensors::planLayerImages(planned_->checkpoint, weights, loop.first, loop.loopLayers(),
                                                  norms);
  float32Norms_ = safetensors::float32Norms(norms, weights);
}

WeightFile Qwen3_8PassWeightsFiles::layer(uint32_t weightLayer) {
  if (weightLayer < first_ || weightLayer - first_ >= planned_->images.size())
    throw WeightStoreError("a loop's pass weights hold no layer " + std::to_string(weightLayer));
  return loadImage(backend_, images_, "pass-weights/",
                   {planned_, &planned_->images[weightLayer - first_]},
                   [planned = planned_] { planned->checkpoint.checkUnchanged(); });
}

Qwen3_8PassWeights readQwen3_8PassWeights(Qwen3_8PassWeightsFiles &files, const Qwen3_8Layout &layout,
                                          std::vector<WeightFileRecord> &records) {
  const LayerLoop loop = layout.loop();
  const Qwen3_8Layout weights = layout.weightLayout();
  const BlockTargetFormat format{files.float32Norms(), ops::GdnHeadOrder::Grouped};
  Qwen3_8PassWeights pass;
  pass.layers.reserve(loop.loopLayers());
  // A loop layer's weights, as the target's own layers read
  // (readQwenTargetWeights): its input norm, mixer, post-attention norm and
  // dense FFN, of the same shapes its weight layer's images hold.
  for (uint32_t index = loop.first; index < loop.end; ++index) {
    WeightFile file = files.layer(index);
    Qwen3_8LayerWeights &layer = pass.layers.emplace_back();
    layer.inputNorm = format.norm(file, weights.hiddenSize, "input-norm");
    layer.mixer = readQwenMixer(file, format, weights, weights.isFullAttentionLayer(index));
    layer.postAttentionNorm = format.norm(file, weights.hiddenSize, "post-attention-norm");
    layer.gateProjection = format.projection(file, weights.intermediateSize, weights.hiddenSize, "mlp-gate");
    layer.upProjection = format.projection(file, weights.intermediateSize, weights.hiddenSize, "mlp-up");
    layer.downProjection = format.projection(file, weights.hiddenSize, weights.intermediateSize, "mlp-down");
    file.finish();
    records.push_back(file.record());
  }
  return pass;
}

uint64_t qwen3_8PassWeightsImageBytes(const std::filesystem::path &directory, const Qwen3_8Layout &layout) {
  const LayerLoop loop = layout.loop();
  if (!layout.looped())
    throw WeightStoreError("a loop's later passes' weights load for a looped layout alone");
  const Qwen3_8Layout weights = layout.weightLayout();
  const SafetensorsCheckpoint checkpoint(directory);
  const safetensors::NormStorage norms = safetensors::normStorage(checkpoint, weights, loop.first, loop.loopLayers());
  uint64_t bytes = 0;
  for (const gguf::Image &image :
       safetensors::planLayerImages(checkpoint, weights, loop.first, loop.loopLayers(), norms))
    bytes += gguf::loadedBytes(image);
  return bytes;
}

} // namespace splash::model

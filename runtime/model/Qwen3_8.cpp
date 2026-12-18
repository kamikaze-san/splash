#include "model/Qwen3_8.hpp"
#include "model/Qwen3_8PassWeights.hpp"
#include "model/QwenTargetLoader.hpp"

#include <cstring>
#include <map>
#include <stdexcept>

namespace splash::model {
namespace {

// Attaches a Prism ML GGUF's input rotation, which gguf::planImages checked
// names every quantized tensor of the target and its token table: every block
// projection multiplies H (D x) (ops::InputRotation), the token table gathers
// D (H r), and the GDN writes its value heads grouped, the order of the
// rotated output projection's inputs. One signs buffer per input width; the
// manifest fingerprint covers the signs.
void rotateInputs(metal::MetalBackend &backend, Qwen3_8Weights &weights, const GgufRotation &rotation) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::map<uint32_t, metal::MetalBuffer> signs;
  std::string identity = weights.manifestFingerprintSha256 + " input rotation";
  for (const auto &[width, values] : rotation.signs) {
    metal::MetalBuffer buffer = backend.allocateBuffer(width, metal::BufferStorage::Shared, "rotation-signs");
    std::memcpy(buffer.contents(), values.data(), width);
    identity += " " + std::to_string(width) + ":" +
                weightDigest(std::span(reinterpret_cast<const uint8_t *>(values.data()), values.size()));
    signs.emplace(width, std::move(buffer));
  }
  const auto signsOf = [&](uint32_t width) {
    const auto found = signs.find(width);
    if (found == signs.end()) throw WeightStoreError("the rotation has no signs of width " + std::to_string(width));
    return found->second;
  };
  const auto rotate = [&](ops::Projection &projection) { projection.rotation.signs = signsOf(projection.inputSize); };
  for (auto &layer : weights.layers) {
    std::visit([&](auto &mixer) {
      rotate(mixer.inputProjection);
      rotate(mixer.outputProjection);
    }, layer.mixer);
    if (auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) gdn->outputHeadOrder = ops::GdnHeadOrder::Grouped;
    rotate(layer.gateProjection);
    rotate(layer.upProjection);
    rotate(layer.downProjection);
  }
  rotate(weights.logitsProjection);
  weights.tokenEmbedding.rotation.signs = signsOf(weights.tokenEmbedding.inputSize);
  weights.manifestFingerprintSha256 = weightDigest(identity);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

} // namespace

const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &) noexcept { return nullptr; }
std::optional<ops::SwiGluProjections> denseFfn(const Qwen3_8LayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}

const Qwen3_8LayerWeights *loopApplicationWeights(const Qwen3_8Weights &weights, uint32_t application) {
  const LayerLoop loop = weights.layout.loop();
  const uint32_t layer = loop.weightLayer(application);
  // A loop without pass weights runs every pass over the target's own
  // layer structs, exactly as it did before the copy existed
  // (out/PER_PASS_WEIGHTS.md); one that has them binds every pass after
  // the first to its copy of the same weight layer.
  if (loop.pass(application) && weights.passWeights) {
    if (layer - loop.first >= weights.passWeights->layers.size())
      throw std::invalid_argument("a looped Qwen3.8-27B's pass " + std::to_string(loop.pass(application)) +
                                  " has no weights of layer " + std::to_string(layer));
    return &weights.passWeights->layers[layer - loop.first];
  }
  return &weights.layers[layer];
}

GgufTargetPlan ggufTargetPlan(const Qwen3_8Layout &layout) {
  return ggufTargetPlan<Qwen3_8Layout>(layout.weightLayout());
}

SafetensorsTargetPlan safetensorsTargetPlan(const Qwen3_8Layout &layout) {
  return safetensorsTargetPlan<Qwen3_8Layout>(layout.weightLayout());
}

Qwen3_8Weights loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                                  const QwenTargetFiles &files, Qwen3_8LoopFiles *adapter,
                                  Qwen3_8PassWeightsFiles *passWeights) {
  if (layout.looped() != (adapter != nullptr))
    throw WeightStoreError("a looped Qwen3.8-27B layout loads with its LoopRes adapter, and only it");
  if (passWeights && !adapter)
    throw WeightStoreError("a loop's later passes' weights load with its LoopRes adapter");
  // Its weight layers load as a layout without a loop does; the weights keep
  // the layout its target runs.
  const Qwen3_8Layout weightLayout = layout.weightLayout();
  const auto readFfn = [&](WeightFile &file, Qwen3_8LayerWeights &layer, const BlockTargetFormat &format, uint32_t) {
    layer.gateProjection =
        format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate");
    layer.upProjection =
        format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up");
    layer.downProjection =
        format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down");
  };
  Qwen3_8Weights weights = loadQwenTarget<Qwen3_8Weights>(
      backend, weightLayout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        Qwen3_8Weights result =
            readQwenTargetWeights<Qwen3_8Weights>(weightLayout, loader, format, readFfn);
        result.layout = layout;
        return result;
      });
  // The adapter's and the copy's images load after the target's own: their
  // allocations are target weights too, so the plan, the budget, the elastic
  // state/KV budget and the audit all hold the target's whole footprint
  // (out/PER_PASS_WEIGHTS.md).
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  if (adapter) {
    WeightFile file = adapter->open();
    weights.loop = readQwen3_8Loop(file, adapter->plan(), layout);
  }
  // The loop's later passes' weights, read after its own: every pass after
  // the first binds these layer structs instead of the target's own of the
  // same weight layers (out/PER_PASS_WEIGHTS.md).
  if (passWeights) weights.passWeights = readQwen3_8PassWeights(*passWeights, layout, weights.files);
  weights.actualAllocatedBytes +=
      metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
    if (const std::optional<GgufRotation> &rotation = gguf->get().rotation()) rotateInputs(backend, weights, *rotation);
  return weights;
}

} // namespace splash::model

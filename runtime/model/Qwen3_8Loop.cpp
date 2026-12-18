#include "model/Qwen3_8Loop.hpp"

#include "model/GgufFile.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Qwen3_8.hpp"

#include <algorithm>
#include <set>
#include <string>
#include <utility>

namespace splash::model {
namespace {

// The loop's superblocks and the bank's slots, of the layout's loop: the
// superblocks its span holds in the family's attention period, one bank slot
// each plus the prelude's.
struct LoopResSpan final {
  uint32_t superblocks = 0;
  uint32_t bankSlots = 0;
};

LoopResSpan loopResSpan(const Qwen3_8Layout &layout) {
  const LayerLoop loop = layout.loop();
  if (!layout.looped() || !layout.fullAttentionPeriod || loop.loopLayers() % layout.fullAttentionPeriod)
    throw WeightStoreError("a LoopRes adapter loads for a layout whose loop holds whole superblocks");
  if (!layout.loopQueryRank)
    throw WeightStoreError("a looped layout carries no router query rank");
  const uint32_t superblocks = loop.loopLayers() / layout.fullAttentionPeriod;
  return {superblocks, 1 + loop.passes * superblocks};
}

// Adds a source to `table`: its bank slot, its k_loop row and its rel_bias
// column, as the authors' router derives them
// (vllm_loopres/loopres_router.py _compute_static_sources; the oracle's tests
// pin these tables). At the two passes the engine serves, the slot and the
// key agree, and the bias column of the pass before's source is 1 + its
// superblocks after the prelude's, of a this-pass source 1 + its superblock.
void addSource(LoopResSources &table, uint32_t slot, uint32_t key, uint32_t bias) {
  table.slots[table.count] = slot;
  table.keys[table.count] = key;
  table.biases[table.count] = bias;
  ++table.count;
}

} // namespace

std::vector<LoopResSources> loopResSources(const Qwen3_8Layout &layout) {
  const auto [superblocks, bankSlots] = loopResSpan(layout);
  const uint32_t sites = superblocks + 1;
  std::vector<LoopResSources> tables;
  tables.resize(sites);
  for (uint32_t site = 0; site < sites; ++site) {
    LoopResSources &table = tables[site];
    addSource(table, 0, 0, 0); // the prelude's output
    for (uint32_t earlier = 0; earlier < superblocks; ++earlier)
      addSource(table, 1 + earlier, 1 + earlier, 1 + superblocks + earlier);
    const uint32_t same = std::min(site, superblocks);
    for (uint32_t earlier = 0; earlier < same; ++earlier)
      addSource(table, 1 + superblocks + earlier, 1 + superblocks + earlier, 1 + earlier);
    if (table.count > kLoopResMaximumSources)
      throw WeightStoreError("a LoopRes loop of " + std::to_string(bankSlots - 1) +
                             " superblocks over " + std::to_string(layout.loopPasses) +
                             " passes reads " + std::to_string(table.count) + " sources a site, over the " +
                             std::to_string(kLoopResMaximumSources) + " its kernels bound");
    if (table.current() >= bankSlots)
      throw WeightStoreError("a LoopRes site reads more sources than its bank holds");
  }
  return tables;
}

uint32_t loopResBankSlots(const Qwen3_8Layout &layout) { return loopResSpan(layout).bankSlots; }

namespace {

// Plans loop/adapter.bin from the release's tensors: each read once, in the
// order readQwen3_8Loop reads them, of the shape it reads.
class Builder final {
public:
  explicit Builder(const SafetensorsCheckpoint &checkpoint) : checkpoint_(checkpoint), image_("adapter.bin", 0, 0) {}

  // A Gemma RMSNorm of [hidden] weights w: the F32 1 + w the kernels
  // multiply by.
  void norm(const std::string &name, uint64_t hidden) {
    const SourceTensor &tensor = require(name, {hidden});
    image_.copy(rows(name, tensor, 1, hidden), gguf::Conversion::CenteredNorm);
  }
  // A projection the release stores output-major, [outputs][inputs]: the F32
  // rows the float kernel reads.
  void projection(const std::string &name, uint64_t outputs, uint64_t inputs) {
    const SourceTensor &tensor = require(name, {outputs, inputs});
    image_.descriptor(ggml::kF32, outputs, inputs, {}, {outputs * inputs * 4, 0, 0}, name);
    image_.copy(rows(name, tensor, outputs, inputs), gguf::Conversion::WidenToFloat32);
  }
  // The first `count` rows of `rowValues` values of a constant block the
  // release stores as a stack of such rows, widened from its BF16: the k_loop
  // rows and w_pseudo's first pass's sites the engine reads.
  void block(const std::string &name, uint64_t count, uint64_t rowValues) {
    const SourceTensor &tensor = checkpoint_.require(name);
    uint64_t rowsInFile = tensor.shape.empty() ? 0 : 1;
    for (size_t dimension = 0; dimension + 1 < tensor.shape.size(); ++dimension)
      rowsInFile *= tensor.shape[dimension];
    if (!floatValues(tensor) || tensor.shape.empty() || tensor.shape.back() != rowValues || rowsInFile < count)
      throw WeightStoreError("loop adapter tensor shape does not match: " + name);
    read_.insert(name);
    image_.copy(rows(name, tensor, count, rowValues),
                tensor.dtype == "BF16" ? gguf::Conversion::WidenToFloat32 : gguf::Conversion::None);
  }
  // rel_bias [sites][heads][keyRows], its rows whole: F32, as the route
  // kernel indexes them.
  void biases(const std::string &name, uint64_t sites, uint64_t heads, uint64_t keyRows) {
    const SourceTensor &tensor = require(name, {sites, heads, keyRows});
    image_.copy(rows(name, tensor, 1, sites * heads * keyRows), gguf::Conversion::WidenToFloat32);
  }

  // Throws on a tensor of the release it did not read.
  [[nodiscard]] gguf::Image finish() {
    for (const std::string &name : checkpoint_.names(""))
      if (!read_.contains(name))
        throw WeightStoreError("the loop adapter holds a tensor Splash does not run: " + name);
    return image_.finish();
  }

private:
  [[nodiscard]] static bool floatValues(const SourceTensor &tensor) {
    return tensor.dtype == "BF16" || tensor.dtype == "F32";
  }
  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape) {
    const SourceTensor &tensor = checkpoint_.require(name);
    if (!floatValues(tensor)) throw WeightStoreError("loop adapter tensor is not BF16 or F32: " + name);
    if (tensor.shape != shape) throw WeightStoreError("loop adapter tensor shape does not match: " + name);
    read_.insert(name);
    return tensor;
  }
  // `count` rows of `rowValues` values of `tensor`, each of its element size.
  static gguf::TensorRows rows(const std::string &name, const SourceTensor &tensor, uint64_t count,
                               uint64_t rowValues) {
    return {name, tensor.dtype == "BF16" ? ggml::kBF16 : ggml::kF32, tensor.offset, count,
            rowValues * (tensor.dtype == "BF16" ? 2 : 4), {}, tensor.file};
  }

  const SafetensorsCheckpoint &checkpoint_;
  gguf::ImageBuilder image_;
  std::set<std::string> read_;
};

LoopResPlan planConstants(const SafetensorsCheckpoint &checkpoint, const Qwen3_8Layout &layout) {
  const LoopResSpan span = loopResSpan(layout);
  // k_loop's rows, of which the engine reads the prelude's and every pass's
  // superblocks': the passes the engine serves times the superblocks, plus
  // the prelude's. rel_bias's columns agree with them.
  const uint32_t readRows = 1 + layout.loop().passes * span.superblocks;
  const SourceTensor &keys = checkpoint.require("loopres.k_loop");
  const SourceTensor &biases = checkpoint.require("loopres.rel_bias");
  if (keys.shape.size() != 2 || keys.shape[1] != layout.hiddenSize || keys.shape[0] < readRows)
    throw WeightStoreError("the loop adapter's k_loop does not hold the loop's keys");
  if (biases.shape.size() != 3 || biases.shape[0] != span.superblocks + 1 || biases.shape[1] < 1 ||
      biases.shape[2] != keys.shape[0])
    throw WeightStoreError("the loop adapter's rel_bias does not match its k_loop");
  LoopResPlan plan;
  plan.sites = span.superblocks + 1;
  plan.rank = layout.loopQueryRank;
  plan.heads = static_cast<uint32_t>(biases.shape[1]);
  plan.keys = readRows;
  plan.keyRows = static_cast<uint32_t>(keys.shape[0]);
  if (plan.heads != layout.loopHeads)
    throw WeightStoreError("the loop adapter's rel_bias holds " + std::to_string(plan.heads) +
                           " heads, not the " + std::to_string(layout.loopHeads) +
                           " its manifest names");
  if (layout.hiddenSize % plan.heads)
    throw WeightStoreError("the loop adapter's heads do not divide the target's hidden size");
  if (!plan.rank || plan.rank % 8)
    throw WeightStoreError("the loop adapter's query rank " + std::to_string(plan.rank) +
                           " is not a whole group of the float kernels' 8");
  return plan;
}

gguf::Image planImage(const SafetensorsCheckpoint &checkpoint, const Qwen3_8Layout &layout, LoopResPlan &plan) {
  plan = planConstants(checkpoint, layout);
  const uint64_t hidden = layout.hiddenSize;
  const uint32_t readRows = 1 + layout.loop().passes * (plan.sites - 1);
  Builder b(checkpoint);
  b.norm("loopres.norm_key.weight", hidden);
  b.norm("loopres.norm_query.weight", hidden);
  for (uint32_t site = 0; site < plan.sites; ++site) {
    b.projection("loopres.A_q." + std::to_string(site), plan.rank, hidden);
    b.projection("loopres.B_q." + std::to_string(site), hidden, plan.rank);
  }
  // k_loop's and w_pseudo's first rows: the two passes the engine serves
  // read no more of them.
  b.block("loopres.k_loop", readRows, hidden);
  b.biases("loopres.rel_bias", plan.sites, plan.heads, plan.keyRows);
  b.block("loopres.w_pseudo", plan.sites, hidden);
  return b.finish();
}

// A float projection of the image's segment, of `outputs` rows of `inputs`.
ops::Projection projection(ops::QuantizedSegment segment, uint32_t outputs, uint32_t inputs, std::string_view label) {
  if (segment.outputSize != outputs || segment.inputSize != inputs)
    throw WeightStoreError("loop adapter projection does not match: " + std::string(label));
  return ops::Projection{outputs, inputs, ops::BlockWeights{{std::move(segment)}}};
}
ops::Projection readProjection(WeightFile &file, uint32_t outputs, uint32_t inputs, std::string_view label) {
  return projection(readFloatSegment(file, label), outputs, inputs, label);
}

} // namespace

Qwen3_8LoopFiles::Qwen3_8LoopFiles(metal::MetalBackend &backend, WeightImages &images,
                                   const std::filesystem::path &directory, const Qwen3_8Layout &layout)
    : backend_(backend), images_(images), planned_(std::make_shared<Planned>(directory)) {
  planned_->image = planImage(planned_->checkpoint, layout, plan_);
}

WeightFile Qwen3_8LoopFiles::open() {
  return loadImage(backend_, images_, "loop/", {planned_, &planned_->image},
                   [planned = planned_] { planned->checkpoint.checkUnchanged(); });
}

LoopResWeights readQwen3_8Loop(WeightFile &file, const LoopResPlan &plan, const Qwen3_8Layout &layout) {
  const uint64_t hidden = layout.hiddenSize;
  LoopResWeights loop;
  loop.plan = plan;
  loop.keyNorm = readNorm(file, hidden, true, "loop-key-norm");
  loop.queryNorm = readNorm(file, hidden, true, "loop-query-norm");
  loop.queryDown.reserve(plan.sites);
  loop.queryUp.reserve(plan.sites);
  for (uint32_t site = 0; site < plan.sites; ++site) {
    loop.queryDown.push_back(readProjection(file, plan.rank, hidden, "loop-query-down"));
    loop.queryUp.push_back(readProjection(file, hidden, plan.rank, "loop-query-up"));
  }
  loop.kLoop = file.section(uint64_t{plan.keys} * hidden * sizeof(float), "loop-k-loop");
  loop.relBias =
      file.section(uint64_t{plan.sites} * plan.heads * plan.keyRows * sizeof(float), "loop-rel-bias");
  loop.pseudo = file.section(uint64_t{plan.sites} * hidden * sizeof(float), "loop-pseudo");
  loop.sites = loopResSources(layout);
  file.finish();
  return loop;
}

uint64_t qwen3_8LoopImageBytes(const std::filesystem::path &directory, const Qwen3_8Layout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  LoopResPlan plan;
  return planImage(checkpoint, layout, plan).bytes;
}

} // namespace splash::model

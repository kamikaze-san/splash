#include "model/Qwen3_8LoopSteps.hpp"

#include "Checked.hpp"
#include "model/Qwen3_8.hpp"
#include "model/Qwen3_8Loop.hpp"

#include <stdexcept>

namespace splash::model {
namespace {

constexpr uint32_t kBudgetRows = ExecutionLimits::prefillTokenBudget;

} // namespace

Qwen3_8LoopSteps::Qwen3_8LoopSteps(const Qwen3_8Layout &layout, const QwenTargetGeometry &geometry,
                                   metal::MetalBackend &backend, uint32_t prefillChunks)
    : backend_(backend), prefillChunks_(prefillChunks), prefillRows_(kBudgetRows),
      decodeRows_(decodeStorageRows(geometry.lanes)),
      bankRowBytes_(uint64_t{loopResBankSlots(layout)} * layout.hiddenSize * sizeof(uint16_t)),
      lowRowBytes_(uint64_t{layout.loopQueryRank} * sizeof(uint16_t)),
      queryRowBytes_(uint64_t{layout.hiddenSize} * sizeof(float)) {
  // Each chunk holds up to a whole budget's rows (Runtime's preparePrefill
  // fills every chunk to kBudgetRows), which its bank must hold; the query's
  // rows one site's step writes and reads before the next chunk's does, so
  // the chunks share them.
  if (!prefillChunks_) throw std::invalid_argument("a looped dense prefill holds no chunks");
  const uint64_t bankBytes = alignUp(bankRowBytes_ * prefillRows_);
  const uint64_t lowBytes = alignUp(lowRowBytes_ * prefillRows_);
  const uint64_t queryBytes = alignUp(queryRowBytes_ * prefillRows_);
  prefill_ = backend_.allocateBuffer(bankBytes * prefillChunks_ + lowBytes + queryBytes,
                                     metal::BufferStorage::Shared, "qwen3-8-loop-prefill");
  decode_ = backend_.allocateBuffer(alignUp(bankRowBytes_ * decodeRows_) + alignUp(lowRowBytes_ * decodeRows_) +
                                        alignUp(queryRowBytes_ * decodeRows_),
                                    metal::BufferStorage::Shared, "qwen3-8-loop-decode");
  allocated_ = scratchBytes(layout, geometry, prefillChunks);
}

QwenTargetScratchBytes Qwen3_8LoopSteps::scratchBytes(const Qwen3_8Layout &layout,
                                                     const QwenTargetGeometry &geometry,
                                                     uint32_t prefillChunks) {
  if (!layout.looped()) return {};
  if (!prefillChunks) return {};
  if (!layout.loopQueryRank)
    throw std::invalid_argument("a looped dense layout carries no router query rank");
  const uint32_t rows = kBudgetRows;
  const uint64_t bank = uint64_t{loopResBankSlots(layout)} * layout.hiddenSize * sizeof(uint16_t);
  const uint64_t prefill =
      alignUp(bank * rows) * prefillChunks +
      alignUp(uint64_t{layout.loopQueryRank} * sizeof(uint16_t) * rows) +
      alignUp(uint64_t{layout.hiddenSize} * sizeof(float) * rows);
  const uint32_t decodeRows = decodeStorageRows(geometry.lanes);
  const uint64_t decode = alignUp(bank * decodeRows) +
                          alignUp(uint64_t{layout.loopQueryRank} * sizeof(uint16_t) * decodeRows) +
                          alignUp(uint64_t{layout.hiddenSize} * sizeof(float) * decodeRows);
  return {prefill, decode};
}

LoopResScratch Qwen3_8LoopSteps::prefillScratch(uint32_t index) const {
  if (index >= prefillChunks_) throw std::out_of_range("Qwen3.8 loop prefill chunk");
  const uint64_t bankBytes = alignUp(bankRowBytes_ * prefillRows_);
  const uint64_t lowBytes = alignUp(lowRowBytes_ * prefillRows_);
  return {.bank = backend_.view(prefill_, index * bankBytes, bankBytes),
          .low = backend_.view(prefill_, prefillChunks_ * bankBytes, lowBytes),
          .query = backend_.view(prefill_, prefillChunks_ * bankBytes + lowBytes,
                                 alignUp(queryRowBytes_ * prefillRows_))};
}

LoopResScratch Qwen3_8LoopSteps::verifyScratch(uint32_t rows) const {
  if (!rows || rows > decodeRows_) throw std::out_of_range("Qwen3.8 loop verify rows");
  const uint64_t bankBytes = alignUp(bankRowBytes_ * decodeRows_);
  const uint64_t lowBytes = alignUp(lowRowBytes_ * decodeRows_);
  return {.bank = backend_.view(decode_, 0, bankRowBytes_ * rows),
          .low = backend_.view(decode_, bankBytes, lowRowBytes_ * rows),
          .query = backend_.view(decode_, bankBytes + lowBytes, queryRowBytes_ * rows)};
}

} // namespace splash::model

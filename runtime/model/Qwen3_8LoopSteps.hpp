#pragma once

// The step scratch a looped dense Qwen3.8 target keeps itself beside the
// arenas (model/Qwen3_8Loop.hpp's router): its bank, one slot a source, and
// the rows of each site's query, its low-rank and up-projected values.

#include "model/QwenTarget.hpp"

#include "metal/MetalBackend.hpp"

#include <cstdint>

namespace splash::model {

struct Qwen3_8Layout;

// The scratch of a step's rows (a prefill chunk's or a decode step's): the
// bank's slots, each a step's rows of raw bf16 residuals, and the query's
// low-rank rows and up-projected fp32 rows.
struct LoopResScratch final {
  metal::MetalBuffer bank;
  metal::MetalBuffer low;
  metal::MetalBuffer query;
};

class Qwen3_8LoopSteps final {
public:
  // Scratch for prefill commands of up to `prefillChunks` chunks of a looped
  // `layout`, each of whose chunks holds up to a prefill token budget's rows
  // (a whole budget's worth of bank, the chunks sharing the query's rows).
  Qwen3_8LoopSteps(const Qwen3_8Layout &layout, const QwenTargetGeometry &geometry,
                   metal::MetalBackend &backend, uint32_t prefillChunks);
  // The scratch a looped `layout`'s commands need, of a geometry whose decode
  // steps hold at most its lanes' rows (qwenTargetScratchBytes); none without
  // a loop.
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const Qwen3_8Layout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks);
  // What the constructor allocated, scratchBytes' of its layout.
  [[nodiscard]] QwenTargetScratchBytes allocatedBytes() const noexcept { return allocated_; }
  // Chunk `index`'s scratch of a prefill command.
  [[nodiscard]] LoopResScratch prefillScratch(uint32_t index) const;
  // The scratch of a decode step's first `rows` rows, which a step's forward
  // takes at its most rows.
  [[nodiscard]] LoopResScratch verifyScratch(uint32_t rows) const;

private:
  metal::MetalBackend &backend_;
  // The rows of a prefill command's chunks and of a decode step's most rows,
  // and the bank's bytes a row of each.
  uint32_t prefillChunks_ = 0;
  uint32_t prefillRows_ = 0;
  uint32_t decodeRows_ = 0;
  uint64_t bankRowBytes_ = 0;
  uint64_t lowRowBytes_ = 0;
  uint64_t queryRowBytes_ = 0;
  // The prefill scratch: the bank's slots per chunk, then the query's shared
  // low-rank and up-projected rows. The decode scratch: the same tensors for
  // a step's most rows.
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
  QwenTargetScratchBytes allocated_{};
};

} // namespace splash::model

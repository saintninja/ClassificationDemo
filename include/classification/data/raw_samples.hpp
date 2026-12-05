#pragma once

#include <optional>
#include <span>
#include <string>
#include <vector>

#include "classification/core/matrix.hpp"
#include "classification/core/result.hpp"
#include "classification/io/csv_table.hpp"

namespace classification {

struct SampleRequest {
  std::vector<std::string> feature_columns{};
  std::optional<std::string> text_column{};
  std::string label_column;
};

struct RawSamples {
  Matrix numeric;
  std::vector<std::string> texts;
  std::vector<std::string> label_texts;
  std::size_t skipped_row_count = 0;

  [[nodiscard]] std::size_t Size() const noexcept { return label_texts.size(); }
  [[nodiscard]] bool IsText() const noexcept { return !texts.empty(); }
};

[[nodiscard]] Result<RawSamples> ExtractSamples(const CsvTable& table, const SampleRequest& request);
[[nodiscard]] RawSamples TakeSamples(const RawSamples& samples, std::span<const std::size_t> indices);

}

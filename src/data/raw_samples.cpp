// ClussificationDemo - pure C++ library for demo classification algos
// Copyright (C) 2026 Stanislav Furmavnin (GitHub: saintninja)
// SPDX-License-Identifier: LicenseRef-EIL-1.0
//
// This program is licensed under the Educational Integrity License (EIL) v1.0.
// You may use, modify, and distribute this file strictly for Permitted Uses
// (commercial or personal non-evaluated projects).
//
// ANY USE FOR ACADEMIC WORK OR SUBMISSION FOR CREDIT IS STRICTLY PROHIBITED.
// Any modification or redistribution must retain this license under Copyleft terms.
//
// See the full LICENSE file in the repository root for terms and conditions.
#include "classification/data/raw_samples.hpp"

#include <cmath>
#include <cstdlib>
#include <format>

namespace classification {

namespace {

bool IsMissingToken(std::string_view cell) {
  return cell.empty() || cell == "NA" || cell == "N/A" || cell == "NaN" || cell == "nan" ||
         cell == "null" || cell == "NULL";
}

std::optional<double> ParseFiniteNumber(const std::string& text) {
  if (text.empty()) {
    return std::nullopt;
  }
  char* parsed_end = nullptr;
  const double value = std::strtod(text.c_str(), &parsed_end);
  if (parsed_end != text.c_str() + text.size() || !std::isfinite(value)) {
    return std::nullopt;
  }
  return value;
}

}

Result<RawSamples> ExtractSamples(const CsvTable& table, const SampleRequest& request) {
  const bool has_features = !request.feature_columns.empty();
  if (has_features == request.text_column.has_value()) {
    return Failure("select either numeric feature columns or one text column");
  }
  const auto label_index = table.ColumnIndex(request.label_column);
  if (!label_index) {
    return Failure(std::format("label column '{}' not found in the input file", request.label_column));
  }

  std::vector<std::size_t> feature_indices;
  for (const std::string& name : request.feature_columns) {
    const auto index = table.ColumnIndex(name);
    if (!index) {
      return Failure(std::format("column '{}' not found in the input file", name));
    }
    feature_indices.push_back(*index);
  }
  std::size_t text_index = 0;
  if (request.text_column) {
    const auto index = table.ColumnIndex(*request.text_column);
    if (!index) {
      return Failure(std::format("text column '{}' not found in the input file", *request.text_column));
    }
    text_index = *index;
  }

  RawSamples samples;
  for (std::size_t row = 0; row < table.rows.size(); ++row) {
    const auto& cells = table.rows[row];
    if (IsMissingToken(cells[*label_index])) {
      ++samples.skipped_row_count;
      continue;
    }
    if (request.text_column) {
      if (IsMissingToken(cells[text_index])) {
        ++samples.skipped_row_count;
        continue;
      }
      samples.texts.push_back(cells[text_index]);
      samples.label_texts.push_back(cells[*label_index]);
      continue;
    }

    std::vector<double> features;
    bool has_missing_value = false;
    for (const std::size_t column : feature_indices) {
      if (IsMissingToken(cells[column])) {
        has_missing_value = true;
        break;
      }
      const auto number = ParseFiniteNumber(cells[column]);
      if (!number) {
        return Failure(std::format("column '{}' contains non-numeric value '{}' in data row {}",
                                   table.header[column], cells[column], row + 1));
      }
      features.push_back(*number);
    }
    if (has_missing_value) {
      ++samples.skipped_row_count;
      continue;
    }
    samples.numeric.AppendRow(features);
    samples.label_texts.push_back(cells[*label_index]);
  }

  if (samples.Size() == 0) {
    return Failure("no usable rows: every row has missing values in the selected columns");
  }
  return samples;
}

RawSamples TakeSamples(const RawSamples& samples, std::span<const std::size_t> indices) {
  RawSamples taken;
  for (const std::size_t index : indices) {
    taken.label_texts.push_back(samples.label_texts[index]);
    if (samples.IsText()) {
      taken.texts.push_back(samples.texts[index]);
    } else {
      taken.numeric.AppendRow(samples.numeric.Row(index));
    }
  }
  return taken;
}

}

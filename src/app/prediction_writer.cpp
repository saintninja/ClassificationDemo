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
#include "classification/app/prediction_writer.hpp"

#include <format>

#include "classification/io/csv_table.hpp"

namespace classification {

Result<void> WritePredictions(const std::filesystem::path& path,
                              const std::vector<std::string>& class_names,
                              std::span<const int> true_classes,
                              const std::vector<Prediction>& predictions) {
  CsvTable table;
  table.header = {"true", "predicted"};
  for (const std::string& name : class_names) {
    table.header.push_back("score_" + name);
  }
  for (std::size_t object = 0; object < predictions.size(); ++object) {
    std::vector<std::string> row{class_names[static_cast<std::size_t>(true_classes[object])],
                                 class_names[static_cast<std::size_t>(predictions[object].predicted_class)]};
    for (const double probability : predictions[object].class_probabilities) {
      row.push_back(std::format("{:.10g}", probability));
    }
    table.rows.push_back(std::move(row));
  }
  return WriteCsv(path, table);
}

}

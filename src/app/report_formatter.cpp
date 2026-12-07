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
#include "classification/app/report_formatter.hpp"

#include <algorithm>
#include <format>

namespace classification {

namespace {

constexpr std::size_t kCandidatesPerLine = 4;

std::string JoinNames(const std::vector<std::string>& names) {
  std::string joined;
  for (std::size_t index = 0; index < names.size(); ++index) {
    joined += (index == 0 ? "" : ", ") + names[index];
  }
  return joined;
}

std::string FormatTuning(const TuningSummary& tuning) {
  std::string text = std::format("Tuning:          {} = {:.6g} (cross-validation score {:.4f}; {}; {} evaluations)\n",
                                 tuning.parameter_name, tuning.result.best_parameter,
                                 tuning.result.best_score, tuning.result.method, tuning.result.evaluations);
  const auto& candidates = tuning.result.candidates;
  const bool at_boundary = tuning.parameter_name == "window width" && !candidates.empty() &&
                           (tuning.result.best_parameter <= candidates.front().parameter * (1.0 + 1e-9) ||
                            tuning.result.best_parameter >= candidates.back().parameter * (1.0 - 1e-9));
  if (at_boundary) {
    text += "Note:            the best width is on the border of the search interval; widen it with --width-min / --width-max\n";
  }
  text += "Candidates:\n";
  for (std::size_t index = 0; index < tuning.result.candidates.size(); ++index) {
    const ScoredCandidate& candidate = tuning.result.candidates[index];
    text += std::format("{}{:>10.6g}: {:.4f}", index % kCandidatesPerLine == 0 ? "  " : "   ",
                        candidate.parameter, candidate.score);
    text += (index + 1) % kCandidatesPerLine == 0 || index + 1 == tuning.result.candidates.size() ? "\n" : "";
  }
  return text;
}

std::string FormatHeadline(const PipelineOutcome& outcome) {
  const ClassificationReport& report = outcome.report;
  const std::string scope =
      report.headline_class ? "class " + outcome.class_names[*report.headline_class] : "macro average";
  return std::format(
      "Accuracy:        {:.4f}\n"
      "Precision:       {:.4f}  ({})\n"
      "Recall:          {:.4f}  ({})\n"
      "F-value:         {:.4f}  ({})\n",
      report.accuracy, report.headline.precision, scope, report.headline.recall, scope,
      report.headline.f_value, scope);
}

std::string FormatPerClass(const PipelineOutcome& outcome) {
  std::size_t name_width = 8;
  for (const std::string& name : outcome.class_names) {
    name_width = std::max(name_width, name.size());
  }
  std::string text = std::format("\n{:<{}}  precision  recall  f-value  support\n", "class", name_width);
  const auto add_row = [&](const std::string& name, const ClassMetrics& metrics) {
    text += std::format("{:<{}}  {:>9.4f}  {:>6.4f}  {:>7.4f}  {:>7}\n", name, name_width, metrics.precision,
                        metrics.recall, metrics.f_value, metrics.support);
  };
  for (std::size_t class_index = 0; class_index < outcome.class_names.size(); ++class_index) {
    add_row(outcome.class_names[class_index], outcome.report.per_class[class_index]);
  }
  add_row("macro", outcome.report.macro_average);
  add_row("weighted", outcome.report.weighted_average);
  return text;
}

std::string FormatConfusionMatrix(const PipelineOutcome& outcome) {
  std::size_t width = 9;
  for (const std::string& name : outcome.class_names) {
    width = std::max(width, name.size() + 2);
  }
  std::string text = "\nConfusion matrix (rows: true class, columns: predicted class)\n";
  text += std::format("{:<{}}", "", width);
  for (const std::string& name : outcome.class_names) {
    text += std::format("{:>{}}", name, width);
  }
  text += "\n";
  for (std::size_t true_class = 0; true_class < outcome.class_names.size(); ++true_class) {
    text += std::format("{:<{}}", outcome.class_names[true_class], width);
    for (std::size_t predicted = 0; predicted < outcome.class_names.size(); ++predicted) {
      text += std::format("{:>{}}", outcome.report.confusion.Count(true_class, predicted), width);
    }
    text += "\n";
  }
  return text;
}

}

std::string FormatOutcome(const PipelineOutcome& outcome) {
  std::string text = std::format(
      "Classifier:      {}\n"
      "Features:        {} ({} columns)\n"
      "Objects:         training {}, test {} (rows skipped because of missing values: {})\n"
      "Classes:         {} ({})\n",
      outcome.classifier_description, outcome.feature_description, outcome.feature_count,
      outcome.training_size, outcome.test_size, outcome.skipped_row_count, outcome.class_names.size(),
      JoinNames(outcome.class_names));
  if (outcome.tuning) {
    text += FormatTuning(*outcome.tuning);
  }
  if (outcome.fallback_count > 0) {
    text += std::format("Empty windows:   {} test objects had no training object in the window; the most frequent class was used\n",
                        outcome.fallback_count);
  }
  text += std::format("Time:            tuning and fitting {:.1f} ms, prediction {:.1f} ms\n",
                      outcome.tuning_and_fit_milliseconds, outcome.prediction_milliseconds);
  text += FormatHeadline(outcome);
  text += FormatPerClass(outcome);
  text += FormatConfusionMatrix(outcome);
  return text;
}

}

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
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "classification/app/window_options.hpp"
#include "classification/classifiers/likelihood_models.hpp"
#include "classification/classifiers/neighbor_weights.hpp"
#include "classification/classifiers/window_kernels.hpp"
#include "classification/distance/metric_factory.hpp"
#include "classification/evaluation/confusion_matrix.hpp"
#include "classification/io/csv_table.hpp"
#include "classification/optimization/scalar_optimizer.hpp"
#include "classification/text/tokenizer.hpp"
#include "classification/text/vocabulary.hpp"

namespace classification {

enum class AlgorithmKind { kKnn, kWeightedKnn, kParzen, kNaiveBayes };

struct RunConfiguration {
  std::filesystem::path train_path;
  std::optional<std::filesystem::path> test_path;
  std::optional<double> test_fraction;
  bool shuffle_before_split = true;
  CsvFormat csv_format;

  std::vector<std::string> feature_columns;
  std::optional<std::string> text_column;
  std::string label_column;
  bool standardize_features = false;

  TokenizerOptions tokenizer;
  VocabularyOptions vocabulary;

  std::optional<std::filesystem::path> predictions_path;
  std::optional<std::string> positive_class;
  std::uint64_t seed = 42;
  std::size_t thread_count = 0;

  AlgorithmKind algorithm = AlgorithmKind::kKnn;
  std::optional<MetricKind> metric;

  std::optional<std::size_t> neighbor_count;
  std::size_t max_neighbors = 25;
  std::size_t fold_count = 5;
  ScoreKind cv_score = ScoreKind::kAccuracy;
  std::size_t tuning_sample_size = 0;

  std::optional<WeightKind> weight;

  std::optional<KernelKind> kernel;
  std::optional<WindowShape> window_shape;
  std::optional<WindowMode> window_mode;
  std::optional<double> window_width;
  std::optional<double> width_min;
  std::optional<double> width_max;
  std::optional<OptimizerKind> width_optimizer;

  std::optional<LikelihoodKind> likelihood;
  std::optional<double> smoothing;
};

}

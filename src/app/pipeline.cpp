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
#include "classification/app/pipeline.hpp"

#include <chrono>
#include <exception>
#include <filesystem>
#include <memory>

#include "classification/app/prediction_writer.hpp"
#include "classification/classifiers/classifier.hpp"
#include "classification/data/class_encoder.hpp"
#include "classification/data/dataset_split.hpp"
#include "classification/data/numeric_feature_extractor.hpp"
#include "classification/data/raw_samples.hpp"
#include "classification/data/text_feature_extractor.hpp"

namespace classification {

namespace {

struct RawSplit {
  RawSamples training;
  RawSamples test;
};

Result<RawSamples> LoadSamples(const std::filesystem::path& path, const RunConfiguration& configuration) {
  const auto table = ReadCsv(path, configuration.csv_format);
  if (!table) {
    return std::unexpected(table.error());
  }
  return ExtractSamples(*table, {.feature_columns = configuration.feature_columns,
                                 .text_column = configuration.text_column,
                                 .label_column = configuration.label_column});
}

Result<RawSplit> LoadTrainingAndTest(const RunConfiguration& configuration) {
  auto training = LoadSamples(configuration.train_path, configuration);
  if (!training) {
    return std::unexpected(training.error());
  }
  if (configuration.test_path) {
    auto test = LoadSamples(*configuration.test_path, configuration);
    if (!test) {
      return std::unexpected(test.error());
    }
    return RawSplit{std::move(*training), std::move(*test)};
  }

  const ClassEncoder encoder(training->label_texts);
  const SplitIndices split = StratifiedSplit(encoder.Encode(training->label_texts),
                                             *configuration.test_fraction, configuration.seed,
                                             configuration.shuffle_before_split);
  RawSplit result{TakeSamples(*training, split.train), TakeSamples(*training, split.test)};
  result.test.skipped_row_count = training->skipped_row_count;
  return result;
}

std::unique_ptr<FeatureExtractor> MakeFeatureExtractor(const RunConfiguration& configuration) {
  if (configuration.text_column) {
    return std::make_unique<TextFeatureExtractor>(configuration.tokenizer, configuration.vocabulary);
  }
  return std::make_unique<NumericFeatureExtractor>(configuration.standardize_features);
}

Result<std::optional<std::size_t>> ResolveHeadlineClass(const RunConfiguration& configuration,
                                                        const ClassEncoder& encoder) {
  if (configuration.positive_class) {
    const auto index = encoder.IndexOf(*configuration.positive_class);
    if (!index) {
      return Failure("the positive class '" + *configuration.positive_class + "' does not occur in the data");
    }
    return index;
  }
  if (encoder.ClassCount() == 2) {
    return std::optional<std::size_t>(1);
  }
  return std::optional<std::size_t>();
}

double MillisecondsSince(std::chrono::steady_clock::time_point start) {
  const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
  return elapsed.count();
}

Result<PipelineOutcome> Execute(const RunConfiguration& configuration) {
  auto raw = LoadTrainingAndTest(configuration);
  if (!raw) {
    return std::unexpected(raw.error());
  }
  if (raw->training.IsText() != raw->test.IsText()) {
    return Failure("the training and test data must both have text or both numeric features");
  }

  std::vector<std::string> all_labels = raw->training.label_texts;
  all_labels.insert(all_labels.end(), raw->test.label_texts.begin(), raw->test.label_texts.end());
  const ClassEncoder encoder(all_labels);
  const std::vector<int> training_classes = encoder.Encode(raw->training.label_texts);
  const std::vector<int> test_classes = encoder.Encode(raw->test.label_texts);
  const auto headline_class = ResolveHeadlineClass(configuration, encoder);
  if (!headline_class) {
    return std::unexpected(headline_class.error());
  }

  const auto extractor = MakeFeatureExtractor(configuration);
  extractor->Fit(raw->training);
  Matrix training_features = extractor->Transform(raw->training);
  const Matrix test_features = extractor->Transform(raw->test);

  PipelineOutcome outcome;
  const auto fit_started_at = std::chrono::steady_clock::now();
  BuiltClassifier built =
      BuildClassifier(configuration, training_features, training_classes, encoder.ClassCount());
  outcome.classifier_description = built.classifier->Describe();
  outcome.tuning = std::move(built.tuning);
  outcome.feature_count = training_features.ColumnCount();
  built.classifier->Fit(std::move(training_features), training_classes, encoder.ClassCount());
  outcome.tuning_and_fit_milliseconds = MillisecondsSince(fit_started_at);

  const auto predict_started_at = std::chrono::steady_clock::now();
  const std::vector<Prediction> predictions =
      PredictAll(*built.classifier, test_features, configuration.thread_count);
  outcome.prediction_milliseconds = MillisecondsSince(predict_started_at);

  std::vector<int> predicted_classes;
  predicted_classes.reserve(predictions.size());
  for (const Prediction& prediction : predictions) {
    predicted_classes.push_back(prediction.predicted_class);
    outcome.fallback_count += prediction.used_fallback ? 1 : 0;
  }

  outcome.feature_description = extractor->Describe();
  outcome.class_names = encoder.Names();
  outcome.training_size = training_classes.size();
  outcome.test_size = test_classes.size();
  outcome.skipped_row_count = raw->training.skipped_row_count + raw->test.skipped_row_count;
  outcome.report = BuildReport(test_classes, predicted_classes, encoder.ClassCount(), *headline_class);

  if (configuration.predictions_path) {
    if (auto written = WritePredictions(*configuration.predictions_path, outcome.class_names,
                                        test_classes, predictions);
        !written) {
      return std::unexpected(written.error());
    }
  }
  return outcome;
}

}

Result<PipelineOutcome> RunPipeline(const RunConfiguration& configuration) {
  try {
    return Execute(configuration);
  } catch (const std::exception& error) {
    return Failure(error.what());
  }
}

}

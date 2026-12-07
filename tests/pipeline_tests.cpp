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
#include <cmath>
#include <filesystem>

#include "classification/app/pipeline.hpp"
#include "classification/io/csv_table.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

const std::filesystem::path kDataDirectory = CLASSIFICATION_DATA_DIR;

RunConfiguration IrisConfiguration(AlgorithmKind algorithm) {
  RunConfiguration configuration;
  configuration.train_path = kDataDirectory / "iris.csv";
  configuration.test_fraction = 0.3;
  configuration.feature_columns = {"sepal_length", "sepal_width", "petal_length", "petal_width"};
  configuration.label_column = "species";
  configuration.algorithm = algorithm;
  return configuration;
}

RunConfiguration SpamConfiguration(AlgorithmKind algorithm) {
  RunConfiguration configuration;
  configuration.train_path = kDataDirectory / "spam_sample.csv";
  configuration.test_fraction = 0.3;
  configuration.text_column = "message";
  configuration.label_column = "label";
  configuration.algorithm = algorithm;
  return configuration;
}

PipelineOutcome Run(const RunConfiguration& configuration) {
  return ValueOrFail(RunPipeline(configuration), "pipeline must succeed");
}

void KnnTunesKByCrossValidation() {
  const PipelineOutcome outcome = Run(IrisConfiguration(AlgorithmKind::kKnn));
  Expect(outcome.tuning.has_value() && outcome.tuning->parameter_name == "k", "k is chosen by cross-validation");
  Expect(outcome.report.accuracy > 0.9, "iris accuracy");
  Expect(outcome.training_size == 105 && outcome.test_size == 45, "70/30 split");
}

void ManualKSkipsCrossValidation() {
  RunConfiguration configuration = IrisConfiguration(AlgorithmKind::kKnn);
  configuration.neighbor_count = 3;
  const PipelineOutcome outcome = Run(configuration);
  Expect(!outcome.tuning.has_value(), "no tuning with a given k");
  Expect(outcome.classifier_description.find("k=3") != std::string::npos, "the given k is used");
}

void WeightedKnnWorksWithEveryWeight() {
  for (const WeightKind weight : {WeightKind::kUniform, WeightKind::kInverse, WeightKind::kInverseSquare,
                                  WeightKind::kGaussian, WeightKind::kDudani, WeightKind::kRank}) {
    RunConfiguration configuration = IrisConfiguration(AlgorithmKind::kWeightedKnn);
    configuration.weight = weight;
    configuration.neighbor_count = 5;
    Expect(Run(configuration).report.accuracy > 0.9, "iris accuracy for every weight function");
  }
}

void ParzenWindowOptimizesItsWidth() {
  RunConfiguration configuration = IrisConfiguration(AlgorithmKind::kParzen);
  const PipelineOutcome outcome = Run(configuration);
  Expect(outcome.tuning.has_value() && outcome.tuning->parameter_name == "window width", "the width is optimized");
  Expect(outcome.classifier_description.find("kernel: rectangular") != std::string::npos, "rectangular by default");
  Expect(outcome.classifier_description.find("chebyshev") != std::string::npos, "square window by default");
  Expect(outcome.report.accuracy > 0.85, "iris accuracy");
}

void ParzenWindowShapesAndModes() {
  RunConfiguration round = IrisConfiguration(AlgorithmKind::kParzen);
  round.window_shape = WindowShape::kRound;
  round.kernel = KernelKind::kEpanechnikov;
  round.width_optimizer = OptimizerKind::kGridSearch;
  Expect(Run(round).report.accuracy > 0.85, "round window with the grid search");

  RunConfiguration adaptive = IrisConfiguration(AlgorithmKind::kParzen);
  adaptive.window_mode = WindowMode::kAdaptive;
  adaptive.window_shape = WindowShape::kRound;
  const PipelineOutcome outcome = Run(adaptive);
  Expect(outcome.tuning && outcome.tuning->parameter_name == "k", "k is tuned for the adaptive window");

  RunConfiguration fixed = IrisConfiguration(AlgorithmKind::kParzen);
  fixed.window_width = 1.0;
  Expect(!Run(fixed).tuning.has_value(), "a given width skips the optimization");
}

void NaiveBayesClassifiesNumericData() {
  const PipelineOutcome outcome = Run(IrisConfiguration(AlgorithmKind::kNaiveBayes));
  Expect(outcome.report.accuracy > 0.85, "gaussian naive Bayes on iris");
  Expect(outcome.classifier_description.find("gaussian") != std::string::npos, "gaussian model for numbers");
}

void SpamMessagesAreClassifiedFromWordMarks() {
  const PipelineOutcome bayes = Run(SpamConfiguration(AlgorithmKind::kNaiveBayes));
  Expect(bayes.classifier_description.find("bernoulli") != std::string::npos, "bernoulli model for text");
  Expect(bayes.report.accuracy > 0.95, "spam accuracy");
  Expect(bayes.class_names == std::vector<std::string>({"ham", "spam"}), "classes");
  Expect(bayes.report.headline_class == 1, "spam is the positive class of a binary task");
  Expect(bayes.feature_count > 50, "the vocabulary has the words of the dataset");

  RunConfiguration knn = SpamConfiguration(AlgorithmKind::kKnn);
  knn.metric = MetricKind::kCosine;
  Expect(Run(knn).report.accuracy > 0.95, "k-NN with cosine distance on word marks");
}

void SeparateTrainingAndTestFiles() {
  const CsvTable iris = ValueOrFail(ReadCsv(kDataDirectory / "iris.csv"), "iris");
  CsvTable training;
  CsvTable test;
  training.header = test.header = iris.header;
  for (std::size_t row = 0; row < iris.rows.size(); ++row) {
    (row % 3 == 0 ? test : training).rows.push_back(iris.rows[row]);
  }
  const auto training_path = std::filesystem::temp_directory_path() / "classification_iris_train.csv";
  const auto test_path = std::filesystem::temp_directory_path() / "classification_iris_test.csv";
  Expect(WriteCsv(training_path, training).has_value() && WriteCsv(test_path, test).has_value(), "files are written");

  RunConfiguration configuration = IrisConfiguration(AlgorithmKind::kKnn);
  configuration.train_path = training_path;
  configuration.test_path = test_path;
  configuration.test_fraction.reset();
  configuration.neighbor_count = 3;
  const PipelineOutcome outcome = Run(configuration);
  Expect(outcome.training_size == training.rows.size() && outcome.test_size == test.rows.size(), "sizes of the files");
  Expect(outcome.report.accuracy > 0.9, "accuracy on the separate test file");
}

void PredictionsFileHasProbabilitiesForRocCurves() {
  RunConfiguration configuration = IrisConfiguration(AlgorithmKind::kNaiveBayes);
  configuration.predictions_path = std::filesystem::temp_directory_path() / "classification_predictions.csv";
  const PipelineOutcome outcome = Run(configuration);
  const CsvTable predictions = ValueOrFail(ReadCsv(*configuration.predictions_path), "predictions");
  Expect(predictions.header == std::vector<std::string>({"true", "predicted", "score_setosa", "score_versicolor", "score_virginica"}),
         "header");
  Expect(predictions.rows.size() == outcome.test_size, "one row per test object");
  double sum = 0.0;
  for (std::size_t column = 2; column < predictions.header.size(); ++column) {
    sum += std::stod(predictions.rows.front()[column]);
  }
  ExpectNear(sum, 1.0, 1e-6, "probabilities sum to one");
}

void ErrorsAreReportedNotThrown() {
  RunConfiguration missing = IrisConfiguration(AlgorithmKind::kKnn);
  missing.train_path = kDataDirectory / "no_such_file.csv";
  Expect(!RunPipeline(missing).has_value(), "missing file");

  RunConfiguration unknown_class = IrisConfiguration(AlgorithmKind::kKnn);
  unknown_class.positive_class = "tulip";
  Expect(!RunPipeline(unknown_class).has_value(), "unknown positive class");

  RunConfiguration unknown_column = IrisConfiguration(AlgorithmKind::kKnn);
  unknown_column.feature_columns = {"sepal_length", "nope"};
  Expect(!RunPipeline(unknown_column).has_value(), "unknown column");

  RunConfiguration oversized_k = IrisConfiguration(AlgorithmKind::kKnn);
  oversized_k.max_neighbors = 0;
  Expect(!RunPipeline(oversized_k).has_value(), "no neighbors to try");
}

}

void AddPipelineTests(TestSuite& suite) {
  suite.Add("k-NN tunes k by cross-validation", KnnTunesKByCrossValidation);
  suite.Add("a manual k skips cross-validation", ManualKSkipsCrossValidation);
  suite.Add("weighted k-NN works with every weight function", WeightedKnnWorksWithEveryWeight);
  suite.Add("Parzen window optimizes its width", ParzenWindowOptimizesItsWidth);
  suite.Add("Parzen window shapes and modes", ParzenWindowShapesAndModes);
  suite.Add("naive Bayes classifies numeric data", NaiveBayesClassifiesNumericData);
  suite.Add("spam messages are classified from word marks", SpamMessagesAreClassifiedFromWordMarks);
  suite.Add("separate training and test files", SeparateTrainingAndTestFiles);
  suite.Add("the predictions file has probabilities for ROC curves", PredictionsFileHasProbabilitiesForRocCurves);
  suite.Add("errors are reported, not thrown", ErrorsAreReportedNotThrown);
}

}

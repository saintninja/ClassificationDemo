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
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <string>

#include "classification/data/class_encoder.hpp"
#include "classification/data/dataset_split.hpp"
#include "classification/data/numeric_feature_extractor.hpp"
#include "classification/data/raw_samples.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

CsvTable NumericTable() {
  CsvTable table;
  table.header = {"x", "y", "class"};
  table.rows = {{"1", "2", "u"}, {"NA", "3", "v"}, {"4", "", "v"}, {"5", "6", "v"}, {"7", "8", ""}};
  return table;
}

void ExtractSamplesSkipsIncompleteRows() {
  const RawSamples samples = ValueOrFail(ExtractSamples(NumericTable(), {.feature_columns = {"x", "y"}, .label_column = "class"}), "extract");
  Expect(samples.Size() == 2 && samples.skipped_row_count == 3, "two complete rows remain");
  Expect(samples.label_texts == std::vector<std::string>({"u", "v"}), "labels");
  Expect(samples.numeric(1, 0) == 5.0, "values");
}

void ExtractSamplesValidatesRequest() {
  Expect(!ExtractSamples(NumericTable(), {.feature_columns = {"x", "nope"}, .label_column = "class"}).has_value(), "unknown column");
  Expect(!ExtractSamples(NumericTable(), {.feature_columns = {"x"}, .label_column = "nope"}).has_value(), "unknown label column");
  Expect(!ExtractSamples(NumericTable(), {.label_column = "class"}).has_value(), "nothing selected");
  CsvTable text_table;
  text_table.header = {"x", "class"};
  text_table.rows = {{"abc", "u"}};
  Expect(!ExtractSamples(text_table, {.feature_columns = {"x"}, .label_column = "class"}).has_value(), "non-numeric feature");
}

void ExtractTextSamples() {
  CsvTable table;
  table.header = {"label", "message"};
  table.rows = {{"ham", "hello there"}, {"spam", ""}, {"spam", "win now"}};
  const RawSamples samples = ValueOrFail(ExtractSamples(table, {.text_column = "message", .label_column = "label"}), "extract");
  Expect(samples.IsText() && samples.Size() == 2 && samples.skipped_row_count == 1, "empty message is skipped");
}

void ClassEncoderSortsAndEncodes() {
  const std::vector<std::string> labels{"spam", "ham", "spam"};
  const ClassEncoder encoder(labels);
  Expect(encoder.Names() == std::vector<std::string>({"ham", "spam"}), "sorted names");
  Expect(encoder.Encode(labels) == std::vector<int>({1, 0, 1}), "codes");
  Expect(encoder.IndexOf("spam") == 1 && !encoder.IndexOf("other").has_value(), "lookup");
}

std::vector<int> TwoImbalancedClasses() {
  std::vector<int> classes(80, 0);
  classes.insert(classes.end(), 20, 1);
  return classes;
}

void StratifiedSplitKeepsClassProportions() {
  const std::vector<int> classes = TwoImbalancedClasses();
  const SplitIndices split = StratifiedSplit(classes, 0.25, 4, true);
  Expect(split.test.size() == 25 && split.train.size() == 75, "sizes");
  std::map<int, int> test_counts;
  for (const std::size_t index : split.test) {
    ++test_counts[classes[index]];
  }
  Expect(test_counts[0] == 20 && test_counts[1] == 5, "proportions are kept");
  std::set<std::size_t> distinct(split.train.begin(), split.train.end());
  distinct.insert(split.test.begin(), split.test.end());
  Expect(distinct.size() == classes.size(), "the parts are disjoint and cover the data");
}

void SplitWithoutShuffleTakesTheTail() {
  const std::vector<int> classes{0, 0, 0, 0, 1, 1, 1, 1};
  const SplitIndices split = StratifiedSplit(classes, 0.5, 1, false);
  Expect(split.test == std::vector<std::size_t>({2, 3, 6, 7}), "the tail of every class is the test part");
}

void SplitIsReproducibleAndValidated() {
  const std::vector<int> classes = TwoImbalancedClasses();
  Expect(StratifiedSplit(classes, 0.3, 11, true).test == StratifiedSplit(classes, 0.3, 11, true).test, "same seed");
  Expect(StratifiedSplit(classes, 0.3, 11, true).test != StratifiedSplit(classes, 0.3, 12, true).test, "other seed");
  ExpectThrows([&] { static_cast<void>(StratifiedSplit(classes, 1.0, 1, true)); }, "fraction 1");
}

void NumericExtractorStandardizesWithTrainingStatistics() {
  RawSamples training;
  for (const auto& row : {std::vector<double>{0, 10}, {2, 10}, {4, 10}}) {
    training.numeric.AppendRow(row);
  }
  NumericFeatureExtractor extractor(true);
  extractor.Fit(training);
  RawSamples test;
  test.numeric.AppendRow(std::vector<double>{2, 10});
  const Matrix transformed = extractor.Transform(test);
  ExpectNear(transformed(0, 0), 0.0, 1e-12, "mean maps to zero");
  ExpectNear(transformed(0, 1), 0.0, 1e-12, "constant column is only centred");
  RawSamples shifted;
  shifted.numeric.AppendRow(std::vector<double>{4, 10});
  ExpectNear(extractor.Transform(shifted)(0, 0), 2.0 / std::sqrt(8.0 / 3.0), 1e-12, "training deviation is used");
}

}

void AddDataTests(TestSuite& suite) {
  suite.Add("extracting samples skips incomplete rows", ExtractSamplesSkipsIncompleteRows);
  suite.Add("extracting samples validates the request", ExtractSamplesValidatesRequest);
  suite.Add("extracting text samples", ExtractTextSamples);
  suite.Add("class encoder sorts and encodes", ClassEncoderSortsAndEncodes);
  suite.Add("stratified split keeps class proportions", StratifiedSplitKeepsClassProportions);
  suite.Add("split without shuffle takes the tail", SplitWithoutShuffleTakesTheTail);
  suite.Add("split is reproducible and validated", SplitIsReproducibleAndValidated);
  suite.Add("numeric extractor standardizes with training statistics", NumericExtractorStandardizesWithTrainingStatistics);
}

}

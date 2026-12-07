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
#include <vector>

#include "classification/evaluation/classification_report.hpp"
#include "classification/evaluation/confusion_matrix.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

const std::vector<int> kTruth{0, 0, 0, 1, 1, 2};
const std::vector<int> kPrediction{0, 0, 1, 1, 2, 2};

void ConfusionMatrixMatchesScikitLearn() {
  const ClassificationReport report = BuildReport(kTruth, kPrediction, 3, std::nullopt);
  ExpectNear(report.accuracy, 4.0 / 6.0, 1e-12, "accuracy");
  ExpectNear(report.per_class[0].precision, 1.0, 1e-12, "precision of class 0");
  ExpectNear(report.per_class[0].recall, 2.0 / 3.0, 1e-12, "recall of class 0");
  ExpectNear(report.per_class[0].f_value, 0.8, 1e-12, "f-value of class 0");
  ExpectNear(report.per_class[1].f_value, 0.5, 1e-12, "f-value of class 1");
  ExpectNear(report.per_class[2].f_value, 2.0 / 3.0, 1e-12, "f-value of class 2");
  ExpectNear(report.macro_average.precision, 2.0 / 3.0, 1e-12, "macro precision");
  ExpectNear(report.macro_average.recall, 0.7222222222, 1e-9, "macro recall");
  ExpectNear(report.macro_average.f_value, 0.6555555556, 1e-9, "macro f-value");
  ExpectNear(report.weighted_average.f_value, 0.6777777778, 1e-9, "weighted f-value");
  Expect(report.per_class[0].support == 3 && report.per_class[2].predicted_count == 2, "supports");
  Expect(report.confusion.Count(1, 2) == 1, "confusion cell");
}

void HeadlineFollowsTheChosenClass() {
  const ClassificationReport macro = BuildReport(kTruth, kPrediction, 3, std::nullopt);
  ExpectNear(macro.headline.f_value, macro.macro_average.f_value, 1e-12, "macro headline");
  const ClassificationReport positive = BuildReport(kTruth, kPrediction, 3, 1);
  ExpectNear(positive.headline.precision, 0.5, 1e-12, "positive class headline");
}

void NeverPredictedClassHasZeroPrecision() {
  const std::vector<int> truth{0, 1, 1};
  const std::vector<int> prediction{0, 0, 0};
  const ClassificationReport report = BuildReport(truth, prediction, 2, 1);
  ExpectNear(report.headline.precision, 0.0, 1e-12, "no predictions, no precision");
  ExpectNear(report.headline.f_value, 0.0, 1e-12, "f-value without precision and recall");
}

void ScoreKindsAndValidation() {
  ConfusionMatrix confusion(2);
  confusion.Add(0, 0);
  confusion.Add(1, 1);
  confusion.Add(1, 0);
  ExpectNear(Score(confusion, ScoreKind::kAccuracy), 2.0 / 3.0, 1e-12, "accuracy score");
  Expect(Score(confusion, ScoreKind::kMacroF1) < Score(confusion, ScoreKind::kAccuracy) + 1e-12, "macro f1 score");
  ExpectThrows([&] { confusion.Add(2, 0); }, "class outside the matrix");
  ExpectThrows([] { static_cast<void>(BuildReport({}, {}, 2, std::nullopt)); }, "empty input");
  Expect(ParseScoreKind("macro-f1") == ScoreKind::kMacroF1 && !ParseScoreKind("auc").has_value(), "parsing");
}

}

void AddEvaluationTests(TestSuite& suite) {
  suite.Add("confusion matrix metrics match scikit-learn", ConfusionMatrixMatchesScikitLearn);
  suite.Add("headline follows the chosen class", HeadlineFollowsTheChosenClass);
  suite.Add("a never predicted class has zero precision", NeverPredictedClassHasZeroPrecision);
  suite.Add("score kinds and validation", ScoreKindsAndValidation);
}

}

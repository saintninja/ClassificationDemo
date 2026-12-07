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
#include <map>
#include <random>
#include <set>
#include <vector>

#include "classification/classifiers/neighbor_weights.hpp"
#include "classification/classifiers/window_kernels.hpp"
#include "classification/distance/euclidean_distance.hpp"
#include "classification/optimization/scalar_optimizer.hpp"
#include "classification/tuning/cross_validation.hpp"
#include "classification/tuning/parameter_tuning.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

struct OverlappingBlobs {
  Matrix features;
  std::vector<int> classes;
};

OverlappingBlobs MakeOverlappingBlobs() {
  std::mt19937_64 random_engine(5);
  std::normal_distribution<double> noise(0.0, 1.0);
  OverlappingBlobs blobs;
  for (int object = 0; object < 240; ++object) {
    const int class_index = object % 2;
    blobs.features.AppendRow(std::vector<double>{noise(random_engine) + 2.0 * class_index, noise(random_engine)});
    blobs.classes.push_back(class_index);
  }
  return blobs;
}

void FoldsAreStratifiedAndCoverEveryObject() {
  std::vector<int> classes(70, 0);
  classes.insert(classes.end(), 30, 1);
  const std::vector<Fold> folds = StratifiedFolds(classes, 5, 3);
  Expect(folds.size() == 5, "five folds");
  std::set<std::size_t> validated;
  for (const Fold& fold : folds) {
    int minority = 0;
    for (const std::size_t position : fold.validation_positions) {
      validated.insert(position);
      minority += classes[position];
    }
    Expect(minority == 6, "every fold holds a fifth of the minority class");
    Expect(fold.train_positions.size() + fold.validation_positions.size() == classes.size(), "train and validation cover the data");
  }
  Expect(validated.size() == classes.size(), "every object is validated exactly once");
  ExpectThrows([&] { static_cast<void>(StratifiedFolds(classes, 1, 3)); }, "one fold");
}

void SubsetKeepsEveryClass() {
  std::vector<int> classes(180, 0);
  classes.insert(classes.end(), 20, 1);
  const std::vector<std::size_t> subset = StratifiedSubsetPositions(classes, 50, 2);
  Expect(subset.size() >= 45 && subset.size() <= 55, "about the requested size");
  Expect(std::ranges::any_of(subset, [&](std::size_t position) { return classes[position] == 1; }), "minority class is kept");
  Expect(StratifiedSubsetPositions(classes, 0, 2).size() == classes.size(), "zero means all objects");
}

void CrossValidationPrefersMoreThanOneNeighborOnNoisyData() {
  const OverlappingBlobs blobs = MakeOverlappingBlobs();
  const TuningData data{blobs.features, blobs.classes, 2};
  const TuningResult result = TuneNeighborCount(data, EuclideanDistance(), UniformWeight(), 25, {});
  Expect(result.candidates.size() == 25, "k = 1..25 are evaluated");
  Expect(result.best_parameter > 1.0, "overlapping classes need smoothing");
  Expect(result.best_score >= result.candidates.front().score, "the best k is at least as good as k = 1");
  const auto best = std::ranges::max_element(result.candidates, {}, &ScoredCandidate::score);
  ExpectNear(result.best_score, best->score, 1e-12, "best score is the maximum of the candidates");
}

void CrossValidationIsDeterministicAndThreadIndependent() {
  const OverlappingBlobs blobs = MakeOverlappingBlobs();
  const TuningData data{blobs.features, blobs.classes, 2};
  const TuningResult single = TuneNeighborCount(data, EuclideanDistance(), InverseDistanceWeight(), 15, {.thread_count = 1});
  const TuningResult many = TuneNeighborCount(data, EuclideanDistance(), InverseDistanceWeight(), 15, {.thread_count = 4});
  Expect(single.best_parameter == many.best_parameter, "same best k");
  for (std::size_t index = 0; index < single.candidates.size(); ++index) {
    ExpectNear(single.candidates[index].score, many.candidates[index].score, 1e-12, "same scores");
  }
}

void TuningUsesAtMostTheTrainingSize() {
  Matrix tiny;
  for (const auto& row : {std::vector<double>{0}, {1}, {2}, {10}, {11}, {12}}) {
    tiny.AppendRow(row);
  }
  const std::vector<int> classes{0, 0, 0, 1, 1, 1};
  const TuningData data{tiny, classes, 2};
  const TuningResult result = TuneNeighborCount(data, EuclideanDistance(), UniformWeight(), 25, {.fold_count = 3});
  Expect(result.candidates.size() == 3, "only k < the smallest training fold are possible");
}

void WindowWidthSearchBeatsTheExtremeWidths() {
  const OverlappingBlobs blobs = MakeOverlappingBlobs();
  const TuningData data{blobs.features, blobs.classes, 2};
  const auto range = SuggestWidthRange(blobs.features, EuclideanDistance(), 1);
  Expect(range.first > 0.0 && range.second > range.first, "a valid search interval");
  const TuningResult result =
      TuneWindowWidth(data, EuclideanDistance(), GaussianKernel(), GoldenSectionOptimizer(), {0.02, 50.0}, {});
  Expect(result.best_score > 0.7, "a sensible width separates the blobs");
  Expect(result.best_parameter >= 0.02 && result.best_parameter <= 50.0, "inside the interval");
  Expect(result.evaluations > 15 && result.candidates.size() == result.evaluations, "every evaluation is recorded");
  const ScoredCandidate widest = result.candidates.back();
  const ScoredCandidate narrowest = result.candidates.front();
  Expect(result.best_score >= widest.score && result.best_score >= narrowest.score, "not worse than the interval ends");
}

void AdaptiveWindowNeighborCountIsTuned() {
  const OverlappingBlobs blobs = MakeOverlappingBlobs();
  const TuningData data{blobs.features, blobs.classes, 2};
  const TuningResult result = TuneAdaptiveWindowNeighborCount(data, EuclideanDistance(), RectangularKernel(), 20, {});
  Expect(result.best_parameter >= 1.0 && result.best_parameter <= 20.0, "k is in the range");
  Expect(result.best_score > 0.7, "reasonable accuracy");
}

void CoincidingObjectsCannotBeTuned() {
  Matrix same;
  for (int object = 0; object < 10; ++object) {
    same.AppendRow(std::vector<double>{1.0, 1.0});
  }
  ExpectThrows([&] { static_cast<void>(SuggestWidthRange(same, EuclideanDistance(), 1)); }, "no positive distance");
}

}

void AddTuningTests(TestSuite& suite) {
  suite.Add("folds are stratified and cover every object", FoldsAreStratifiedAndCoverEveryObject);
  suite.Add("a tuning subset keeps every class", SubsetKeepsEveryClass);
  suite.Add("cross-validation prefers more than one neighbor on noisy data", CrossValidationPrefersMoreThanOneNeighborOnNoisyData);
  suite.Add("cross-validation is deterministic and thread independent", CrossValidationIsDeterministicAndThreadIndependent);
  suite.Add("tuning respects the training size", TuningUsesAtMostTheTrainingSize);
  suite.Add("window width search beats the extreme widths", WindowWidthSearchBeatsTheExtremeWidths);
  suite.Add("adaptive window neighbor count is tuned", AdaptiveWindowNeighborCountIsTuned);
  suite.Add("coinciding objects cannot be tuned", CoincidingObjectsCannotBeTuned);
}

}

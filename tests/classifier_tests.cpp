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
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "classification/classifiers/knn_classifier.hpp"
#include "classification/classifiers/naive_bayes_classifier.hpp"
#include "classification/classifiers/parzen_window_classifier.hpp"
#include "classification/classifiers/voting.hpp"
#include "classification/core/parallel.hpp"
#include "classification/distance/euclidean_distance.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

MetricPtr Euclidean() { return std::make_shared<EuclideanDistance>(); }

Matrix MatrixOf(const std::vector<std::vector<double>>& rows) {
  Matrix matrix;
  for (const auto& row : rows) {
    matrix.AppendRow(row);
  }
  return matrix;
}

const std::vector<Neighbor> kNeighbors{{0, 1.0}, {1, 2.0}, {2, 3.0}};
const std::vector<int> kNeighborClasses{0, 1, 1};

Prediction Vote(const NeighborWeight& weight) { return VoteByNeighbors(kNeighbors, kNeighborClasses, 2, weight); }

void WeightsChangeTheVote() {
  Expect(Vote(UniformWeight()).predicted_class == 1, "uniform: two of three neighbors vote for class 1");
  Expect(Vote(InverseDistanceWeight()).predicted_class == 0, "inverse: the nearest neighbor dominates");
  Expect(Vote(InverseSquareDistanceWeight()).predicted_class == 0, "inverse-square");
  const Prediction dudani = Vote(DudaniWeight());
  Expect(dudani.predicted_class == 0, "dudani");
  ExpectNear(dudani.class_probabilities[0], 1.0 / 1.5, 1e-12, "dudani weights are 1, 0.5, 0");
  const Prediction gaussian = Vote(GaussianWeight());
  Expect(gaussian.predicted_class == 1, "gaussian keeps the distant neighbors in the game");
  ExpectNear(gaussian.class_probabilities[0], 0.945959 / (0.945959 + 0.800737 + 0.606531), 1e-5, "gaussian weights");
  const Prediction rank = Vote(RankWeight());
  Expect(rank.predicted_class == 0, "rank: the tie goes to the class of the nearest neighbor");
  ExpectNear(rank.class_probabilities[0], 0.5, 1e-12, "rank weights are 1, 2/3, 1/3");
}

void VotingNeedsNeighbors() {
  ExpectThrows([] { static_cast<void>(VoteByNeighbors({}, kNeighborClasses, 2, UniformWeight())); }, "no neighbors");
}

void KnnClassifiesSeparatedGroups() {
  KnnClassifier knn(3, Euclidean(), std::make_shared<UniformWeight>());
  knn.Fit(MatrixOf({{0, 0}, {0, 1}, {1, 0}, {5, 5}, {5, 6}, {6, 5}}), {0, 0, 0, 1, 1, 1}, 2);
  const Prediction near_first = knn.Predict(std::vector<double>{0.5, 0.5});
  Expect(near_first.predicted_class == 0 && near_first.class_probabilities[0] == 1.0, "first group");
  Expect(knn.Predict(std::vector<double>{5.5, 5.5}).predicted_class == 1, "second group");
  Expect(knn.Describe().starts_with("k-NN"), "classic description");
}

void KnnUsesAtMostTheTrainingSize() {
  KnnClassifier knn(100, Euclidean(), std::make_shared<UniformWeight>());
  knn.Fit(MatrixOf({{0}, {1}, {10}}), {0, 0, 1}, 2);
  ExpectNear(knn.Predict(std::vector<double>{0.0}).class_probabilities[0], 2.0 / 3.0, 1e-12, "k is clipped");
}

void KnnValidatesParameters() {
  ExpectThrows([] { KnnClassifier(0, Euclidean(), std::make_shared<UniformWeight>()); }, "k = 0");
  KnnClassifier knn(1, Euclidean(), std::make_shared<UniformWeight>());
  ExpectThrows([&] { knn.Fit(MatrixOf({{0}, {1}}), {0}, 2); }, "classes do not match objects");
}

Matrix TwoGroupsOnALine() { return MatrixOf({{0}, {1}, {10}, {11}}); }
const std::vector<int> kTwoGroupClasses{0, 0, 1, 1};

void ParzenRectangularWindowCountsObjectsInside() {
  ParzenWindowClassifier parzen(std::make_shared<RectangularKernel>(), std::make_shared<FixedWindowWidth>(2.0), Euclidean());
  parzen.Fit(TwoGroupsOnALine(), kTwoGroupClasses, 2);
  const Prediction inside = parzen.Predict(std::vector<double>{0.5});
  Expect(inside.predicted_class == 0 && inside.class_probabilities[0] == 1.0 && !inside.used_fallback, "window around 0.5");
  const Prediction empty = parzen.Predict(std::vector<double>{5.0});
  Expect(empty.used_fallback, "no training object inside the window");
  ExpectNear(empty.class_probabilities[0], 0.5, 1e-12, "the priors are returned");
}

void ParzenKernelsWeightByDistance() {
  ParzenWindowClassifier parzen(std::make_shared<TriangularKernel>(), std::make_shared<FixedWindowWidth>(10.0), Euclidean());
  parzen.Fit(TwoGroupsOnALine(), kTwoGroupClasses, 2);
  ExpectNear(parzen.Predict(std::vector<double>{0.5}).class_probabilities[0], 1.9 / 1.95, 1e-12, "triangular weights");
  ExpectNear(EpanechnikovKernel().Weight(0.5), 0.75, 1e-12, "epanechnikov");
  ExpectNear(QuarticKernel().Weight(0.5), 0.5625, 1e-12, "quartic");
  ExpectNear(GaussianKernel().Weight(1.0), std::exp(-0.5), 1e-12, "gaussian");
  ExpectNear(RectangularKernel().Weight(1.0), 0.0, 1e-12, "the window is open at its border");
}

void ParzenWindowOfZeroWidthKeepsCoincidingObjects() {
  const std::vector<double> distances{0.0, 3.0};
  const std::vector<int> classes{1, 0};
  const std::vector<double> priors{0.5, 0.5};
  const Prediction prediction = VoteByWindow(distances, classes, priors, RectangularKernel(), 0.0);
  Expect(prediction.predicted_class == 1 && !prediction.used_fallback, "only the coinciding object is inside");
}

void AdaptiveRectangularWindowEqualsKnn() {
  std::mt19937_64 random_engine(3);
  std::normal_distribution<double> noise(0.0, 1.0);
  Matrix features;
  std::vector<int> classes;
  for (int object = 0; object < 80; ++object) {
    const int class_index = object % 2;
    features.AppendRow(std::vector<double>{noise(random_engine) + 1.5 * class_index, noise(random_engine), noise(random_engine)});
    classes.push_back(class_index);
  }
  KnnClassifier knn(5, Euclidean(), std::make_shared<UniformWeight>());
  knn.Fit(features, classes, 2);
  ParzenWindowClassifier parzen(std::make_shared<RectangularKernel>(), std::make_shared<NeighborDistanceWindowWidth>(5), Euclidean());
  parzen.Fit(features, classes, 2);
  for (std::size_t object = 0; object < 30; ++object) {
    const Point query = features.Row(object);
    const Prediction first = knn.Predict(query);
    const Prediction second = parzen.Predict(query);
    Expect(first.predicted_class == second.predicted_class, "same decision");
    ExpectNear(first.class_probabilities[1], second.class_probabilities[1], 1e-12, "same probabilities");
  }
}

void WindowWidthPoliciesValidateParameters() {
  ExpectThrows([] { FixedWindowWidth(0.0); }, "zero width");
  ExpectThrows([] { NeighborDistanceWindowWidth(0); }, "zero neighbors");
  ExpectNear(NeighborDistanceWindowWidth(2).Width(std::vector<double>{4.0, 1.0, 3.0, 2.0}), 3.0, 1e-12,
             "distance to the third neighbor");
}

void BernoulliNaiveBayesMatchesHandCalculation() {
  NaiveBayesClassifier bayes(std::make_unique<BernoulliLikelihood>(1.0));
  bayes.Fit(MatrixOf({{1, 0}, {1, 1}, {0, 1}, {0, 1}}), {0, 0, 1, 1}, 2);
  const Prediction prediction = bayes.Predict(std::vector<double>{1.0, 0.0});
  Expect(prediction.predicted_class == 0, "class 0");
  ExpectNear(prediction.class_probabilities[0], 0.375 / (0.375 + 0.0625), 1e-12, "posterior");
}

void GaussianNaiveBayesSeparatesClasses() {
  NaiveBayesClassifier bayes(std::make_unique<GaussianLikelihood>());
  bayes.Fit(MatrixOf({{0.0}, {1.0}, {-1.0}, {10.0}, {11.0}, {9.0}}), {0, 0, 0, 1, 1, 1}, 2);
  Expect(bayes.Predict(std::vector<double>{3.0}).predicted_class == 0, "closer to class 0");
  Expect(bayes.Predict(std::vector<double>{8.0}).predicted_class == 1, "closer to class 1");
  const Prediction middle = bayes.Predict(std::vector<double>{5.0});
  ExpectNear(middle.class_probabilities[0] + middle.class_probabilities[1], 1.0, 1e-12, "probabilities sum to one");
  ExpectNear(middle.class_probabilities[0], 0.5, 1e-9, "the midpoint is undecided");
}

void NaiveBayesGivesZeroProbabilityToUnseenClasses() {
  NaiveBayesClassifier bayes(std::make_unique<GaussianLikelihood>());
  bayes.Fit(MatrixOf({{0.0}, {1.0}, {10.0}, {11.0}}), {0, 0, 1, 1}, 3);
  const Prediction prediction = bayes.Predict(std::vector<double>{0.5});
  Expect(prediction.class_probabilities.size() == 3 && prediction.class_probabilities[2] == 0.0, "class without training objects");
}

void ParallelPredictionMatchesSequential() {
  KnnClassifier knn(3, Euclidean(), std::make_shared<UniformWeight>());
  knn.Fit(MatrixOf({{0, 0}, {0, 1}, {1, 0}, {5, 5}, {5, 6}, {6, 5}}), {0, 0, 0, 1, 1, 1}, 2);
  const Matrix queries = MatrixOf({{0, 0.2}, {5, 5.5}, {2, 2}, {3, 3}, {4, 4}, {0.1, 0.1}, {6, 6}});
  const auto sequential = PredictAll(knn, queries, 1);
  const auto parallel = PredictAll(knn, queries, 4);
  for (std::size_t object = 0; object < queries.RowCount(); ++object) {
    Expect(sequential[object].predicted_class == parallel[object].predicted_class, "same prediction");
  }
}

void ParallelForPropagatesExceptions() {
  ExpectThrows([] {
    ParallelForRanges(100, 4, [](std::size_t begin, std::size_t) {
      if (begin == 0) {
        throw std::runtime_error("failure in a worker");
      }
    });
  }, "worker exception");
}

}

void AddClassifierTests(TestSuite& suite) {
  suite.Add("neighbor weights change the vote", WeightsChangeTheVote);
  suite.Add("voting needs neighbors", VotingNeedsNeighbors);
  suite.Add("k-NN classifies separated groups", KnnClassifiesSeparatedGroups);
  suite.Add("k-NN clips k to the training size", KnnUsesAtMostTheTrainingSize);
  suite.Add("k-NN validates parameters", KnnValidatesParameters);
  suite.Add("Parzen rectangular window counts objects inside", ParzenRectangularWindowCountsObjectsInside);
  suite.Add("Parzen kernels weight by distance", ParzenKernelsWeightByDistance);
  suite.Add("Parzen window of zero width keeps coinciding objects", ParzenWindowOfZeroWidthKeepsCoincidingObjects);
  suite.Add("adaptive rectangular window equals k-NN", AdaptiveRectangularWindowEqualsKnn);
  suite.Add("window width policies validate parameters", WindowWidthPoliciesValidateParameters);
  suite.Add("Bernoulli naive Bayes matches the hand calculation", BernoulliNaiveBayesMatchesHandCalculation);
  suite.Add("Gaussian naive Bayes separates classes", GaussianNaiveBayesSeparatesClasses);
  suite.Add("naive Bayes gives zero probability to unseen classes", NaiveBayesGivesZeroProbabilityToUnseenClasses);
  suite.Add("parallel prediction matches sequential", ParallelPredictionMatchesSequential);
  suite.Add("parallel for propagates exceptions", ParallelForPropagatesExceptions);
}

}

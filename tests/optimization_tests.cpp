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

#include "classification/optimization/scalar_optimizer.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

double PeakAtThree(double x) { return -std::pow(std::log(x) - std::log(3.0), 2.0); }

void GridSearchFindsThePeakWithinTheGridStep() {
  const OptimizationResult result = GridSearchOptimizer(60).Maximize(PeakAtThree, 0.1, 100.0);
  ExpectNear(std::log(result.argument), std::log(3.0), 0.1, "peak");
  Expect(result.evaluations == 60, "one evaluation per grid point");
}

void GoldenSectionRefinesTheGridResult() {
  const OptimizationResult grid = GridSearchOptimizer(15).Maximize(PeakAtThree, 0.1, 100.0);
  const OptimizationResult golden = GoldenSectionOptimizer(15).Maximize(PeakAtThree, 0.1, 100.0);
  ExpectNear(golden.argument, 3.0, 0.01, "golden section peak");
  Expect(golden.value >= grid.value, "never worse than the coarse grid");
  Expect(golden.evaluations > 15, "refinement evaluates more points");
}

void GoldenSectionFindsANarrowPeakBetweenGridPoints() {
  const auto narrow = [](double x) { return std::exp(-200.0 * std::pow(std::log(x / 7.3), 2.0)); };
  const OptimizationResult result = GoldenSectionOptimizer(25).Maximize(narrow, 0.5, 50.0);
  ExpectNear(result.argument, 7.3, 0.05, "narrow peak");
}

void PlateauReturnsTheFirstMaximum() {
  const OptimizationResult result = GridSearchOptimizer(10).Maximize([](double) { return 1.0; }, 2.0, 20.0);
  ExpectNear(result.argument, 2.0, 1e-9, "the lower bound of a plateau");
}

void InvalidIntervalsAndParametersAreRejected() {
  ExpectThrows([] { static_cast<void>(GridSearchOptimizer().Maximize(PeakAtThree, 5.0, 1.0)); }, "reversed interval");
  ExpectThrows([] { static_cast<void>(GridSearchOptimizer().Maximize(PeakAtThree, 0.0, 1.0)); }, "zero lower bound");
  ExpectThrows([] { GridSearchOptimizer(1); }, "one grid point");
  ExpectThrows([] { GoldenSectionOptimizer(2); }, "too coarse grid");
  Expect(ParseOptimizerKind("golden") == OptimizerKind::kGoldenSection && !ParseOptimizerKind("newton").has_value(), "parsing");
}

}

void AddOptimizationTests(TestSuite& suite) {
  suite.Add("grid search finds the peak within the grid step", GridSearchFindsThePeakWithinTheGridStep);
  suite.Add("golden section refines the grid result", GoldenSectionRefinesTheGridResult);
  suite.Add("golden section finds a narrow peak between grid points", GoldenSectionFindsANarrowPeakBetweenGridPoints);
  suite.Add("a plateau returns the first maximum", PlateauReturnsTheFirstMaximum);
  suite.Add("invalid intervals and parameters are rejected", InvalidIntervalsAndParametersAreRejected);
}

}

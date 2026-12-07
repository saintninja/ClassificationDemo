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

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "classification/core/matrix.hpp"

namespace classification {

struct Prediction {
  int predicted_class = 0;
  std::vector<double> class_probabilities;
  bool used_fallback = false;
};

class Classifier {
 public:
  virtual ~Classifier() = default;

  virtual void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) = 0;
  [[nodiscard]] virtual Prediction Predict(Point object) const = 0;
  [[nodiscard]] virtual std::string Describe() const = 0;
};

[[nodiscard]] std::vector<Prediction> PredictAll(const Classifier& classifier, const Matrix& objects,
                                                 std::size_t thread_count);

}

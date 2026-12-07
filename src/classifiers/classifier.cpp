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
#include "classification/classifiers/classifier.hpp"

#include "classification/core/parallel.hpp"

namespace classification {

std::vector<Prediction> PredictAll(const Classifier& classifier, const Matrix& objects,
                                   std::size_t thread_count) {
  std::vector<Prediction> predictions(objects.RowCount());
  ParallelForRanges(objects.RowCount(), thread_count, [&](std::size_t begin, std::size_t end) {
    for (std::size_t object = begin; object < end; ++object) {
      predictions[object] = classifier.Predict(objects.Row(object));
    }
  });
  return predictions;
}

}

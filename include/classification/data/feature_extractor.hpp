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

#include <string>

#include "classification/core/matrix.hpp"
#include "classification/data/raw_samples.hpp"

namespace classification {

class FeatureExtractor {
 public:
  virtual ~FeatureExtractor() = default;

  virtual void Fit(const RawSamples& training_samples) = 0;
  [[nodiscard]] virtual Matrix Transform(const RawSamples& samples) const = 0;
  [[nodiscard]] virtual std::string Describe() const = 0;
};

}

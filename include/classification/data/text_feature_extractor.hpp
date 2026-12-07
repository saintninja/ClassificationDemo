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

#include "classification/data/feature_extractor.hpp"
#include "classification/text/binary_bag_of_words.hpp"

namespace classification {

class TextFeatureExtractor final : public FeatureExtractor {
 public:
  TextFeatureExtractor(TokenizerOptions tokenizer_options, VocabularyOptions vocabulary_options);

  void Fit(const RawSamples& training_samples) override;
  [[nodiscard]] Matrix Transform(const RawSamples& samples) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  BinaryBagOfWords bag_of_words_;
};

}

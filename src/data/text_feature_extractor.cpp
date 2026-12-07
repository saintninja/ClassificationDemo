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
#include "classification/data/text_feature_extractor.hpp"

#include <format>

namespace classification {

TextFeatureExtractor::TextFeatureExtractor(TokenizerOptions tokenizer_options,
                                           VocabularyOptions vocabulary_options)
    : bag_of_words_(Tokenizer(tokenizer_options), vocabulary_options) {}

void TextFeatureExtractor::Fit(const RawSamples& training_samples) {
  bag_of_words_.Fit(training_samples.texts);
}

Matrix TextFeatureExtractor::Transform(const RawSamples& samples) const {
  return bag_of_words_.Transform(samples.texts);
}

std::string TextFeatureExtractor::Describe() const {
  return std::format("text: binary word marks over a vocabulary of {} words",
                     bag_of_words_.GetVocabulary().Size());
}

}

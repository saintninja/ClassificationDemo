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
#include "classification/text/binary_bag_of_words.hpp"

#include <stdexcept>

namespace classification {

BinaryBagOfWords::BinaryBagOfWords(Tokenizer tokenizer, VocabularyOptions vocabulary_options)
    : tokenizer_(std::move(tokenizer)), vocabulary_options_(vocabulary_options) {}

void BinaryBagOfWords::Fit(std::span<const std::string> messages) {
  std::vector<std::vector<std::string>> tokenized_messages;
  tokenized_messages.reserve(messages.size());
  for (const std::string& message : messages) {
    tokenized_messages.push_back(tokenizer_.Tokenize(message));
  }
  vocabulary_ = Vocabulary::Build(tokenized_messages, vocabulary_options_);
  if (vocabulary_.Size() == 0) {
    throw std::invalid_argument("the vocabulary is empty: the messages contain no usable words");
  }
}

Matrix BinaryBagOfWords::Transform(std::span<const std::string> messages) const {
  Matrix marks(messages.size(), vocabulary_.Size());
  for (std::size_t message = 0; message < messages.size(); ++message) {
    for (const std::string& token : tokenizer_.Tokenize(messages[message])) {
      if (const auto word = vocabulary_.IndexOf(token)) {
        marks(message, *word) = 1.0;
      }
    }
  }
  return marks;
}

}

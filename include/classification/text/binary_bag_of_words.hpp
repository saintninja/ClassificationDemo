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

#include <span>
#include <string>
#include <vector>

#include "classification/core/matrix.hpp"
#include "classification/text/tokenizer.hpp"
#include "classification/text/vocabulary.hpp"

namespace classification {

class BinaryBagOfWords {
 public:
  BinaryBagOfWords(Tokenizer tokenizer, VocabularyOptions vocabulary_options);

  void Fit(std::span<const std::string> messages);
  [[nodiscard]] Matrix Transform(std::span<const std::string> messages) const;

  [[nodiscard]] const Vocabulary& GetVocabulary() const noexcept { return vocabulary_; }

 private:
  Tokenizer tokenizer_;
  VocabularyOptions vocabulary_options_;
  Vocabulary vocabulary_;
};

}

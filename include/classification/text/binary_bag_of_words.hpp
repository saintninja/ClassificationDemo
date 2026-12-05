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

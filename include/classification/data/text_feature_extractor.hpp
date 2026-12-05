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

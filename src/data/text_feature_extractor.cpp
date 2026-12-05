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

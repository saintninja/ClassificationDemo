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
#include <string>
#include <vector>

#include "classification/text/binary_bag_of_words.hpp"
#include "classification/text/tokenizer.hpp"
#include "classification/text/vocabulary.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

using Tokens = std::vector<std::string>;

void TokenizerSplitsAndLowercasesWords() {
  Expect(Tokenizer().Tokenize("Hello, WORLD! Win 1000 now...") == Tokens({"hello", "world", "win", "1000", "now"}),
         "ascii message");
}

void TokenizerHandlesCyrillicAndInvalidBytes() {
  Expect(Tokenizer().Tokenize("Привет, МИР! Ёлка") == Tokens({"привет", "мир", "ёлка"}), "cyrillic");
  Expect(Tokenizer().Tokenize("caf\xE9 au lait") == Tokens({"caf", "au", "lait"}),
         "a latin-1 byte is a separator");
}

void TokenizerOptionsAreRespected() {
  Expect(Tokenizer({.min_token_length = 3}).Tokenize("a an the call 4u") == Tokens({"the", "call"}), "min length");
  Expect(Tokenizer({.keep_numbers = false}).Tokenize("call 0900 now") == Tokens({"call", "now"}), "no numbers");
  Expect(Tokenizer({.lowercase = false}).Tokenize("Free FREE") == Tokens({"Free", "FREE"}), "keep case");
}

void VocabularyOrdersByDocumentFrequency() {
  const std::vector<Tokens> messages{{"free", "prize", "free"}, {"free", "call"}, {"call", "me"}};
  const Vocabulary all = Vocabulary::Build(messages, {});
  Expect(all.Words() == Tokens({"call", "free", "me", "prize"}), "df 2,2 then alphabetical; counted once per message");
  const Vocabulary frequent = Vocabulary::Build(messages, {.min_document_frequency = 2});
  Expect(frequent.Words() == Tokens({"call", "free"}), "min document frequency");
  const Vocabulary limited = Vocabulary::Build(messages, {.max_words = 3});
  Expect(limited.Size() == 3 && limited.IndexOf("prize") == std::nullopt, "max words");
}

void BagOfWordsMarksPresentWords() {
  BinaryBagOfWords bag(Tokenizer(), {});
  const std::vector<std::string> training{"free prize now", "hello friend"};
  bag.Fit(training);
  const std::vector<std::string> messages{"FREE free hello", "unknown words only"};
  const Matrix marks = bag.Transform(messages);
  Expect(marks.ColumnCount() == bag.GetVocabulary().Size(), "one column per vocabulary word");
  const auto free_word = *bag.GetVocabulary().IndexOf("free");
  const auto prize_word = *bag.GetVocabulary().IndexOf("prize");
  const auto hello_word = *bag.GetVocabulary().IndexOf("hello");
  Expect(marks(0, free_word) == 1.0 && marks(0, hello_word) == 1.0 && marks(0, prize_word) == 0.0,
         "marks are 1 for present words and 0 otherwise");
  double second_row_sum = 0.0;
  for (const double mark : marks.Row(1)) {
    second_row_sum += mark;
  }
  Expect(second_row_sum == 0.0, "words outside the vocabulary are ignored");
}

void EmptyVocabularyIsRejected() {
  BinaryBagOfWords bag(Tokenizer(), {});
  const std::vector<std::string> only_punctuation{"!!!", "..."};
  ExpectThrows([&] { bag.Fit(only_punctuation); }, "no words at all");
}

}

void AddTextTests(TestSuite& suite) {
  suite.Add("tokenizer splits and lowercases words", TokenizerSplitsAndLowercasesWords);
  suite.Add("tokenizer handles cyrillic and invalid bytes", TokenizerHandlesCyrillicAndInvalidBytes);
  suite.Add("tokenizer options are respected", TokenizerOptionsAreRespected);
  suite.Add("vocabulary orders words by document frequency", VocabularyOrdersByDocumentFrequency);
  suite.Add("bag of words marks present words with 1", BagOfWordsMarksPresentWords);
  suite.Add("empty vocabulary is rejected", EmptyVocabularyIsRejected);
}

}

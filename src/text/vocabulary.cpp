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
#include "classification/text/vocabulary.hpp"

#include <algorithm>
#include <unordered_set>

namespace classification {

Vocabulary::Vocabulary(std::vector<std::string> words) : words_(std::move(words)) {
  index_of_word_.reserve(words_.size());
  for (std::size_t index = 0; index < words_.size(); ++index) {
    index_of_word_.emplace(words_[index], index);
  }
}

Vocabulary Vocabulary::Build(std::span<const std::vector<std::string>> tokenized_messages,
                             const VocabularyOptions& options) {
  std::unordered_map<std::string, std::size_t> document_frequency;
  for (const auto& tokens : tokenized_messages) {
    const std::unordered_set<std::string> distinct_words(tokens.begin(), tokens.end());
    for (const std::string& word : distinct_words) {
      ++document_frequency[word];
    }
  }

  std::vector<std::pair<std::string, std::size_t>> candidates;
  for (const auto& [word, frequency] : document_frequency) {
    if (frequency >= options.min_document_frequency) {
      candidates.emplace_back(word, frequency);
    }
  }
  std::ranges::sort(candidates, [](const auto& first, const auto& second) {
    return first.second != second.second ? first.second > second.second : first.first < second.first;
  });
  if (options.max_words > 0 && candidates.size() > options.max_words) {
    candidates.resize(options.max_words);
  }

  std::vector<std::string> words;
  words.reserve(candidates.size());
  for (auto& candidate : candidates) {
    words.push_back(std::move(candidate.first));
  }
  return Vocabulary(std::move(words));
}

std::optional<std::size_t> Vocabulary::IndexOf(const std::string& word) const {
  const auto position = index_of_word_.find(word);
  if (position == index_of_word_.end()) {
    return std::nullopt;
  }
  return position->second;
}

}

#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace classification {

struct VocabularyOptions {
  std::size_t min_document_frequency = 1;
  std::size_t max_words = 0;
};

class Vocabulary {
 public:
  Vocabulary() = default;
  explicit Vocabulary(std::vector<std::string> words);

  [[nodiscard]] static Vocabulary Build(std::span<const std::vector<std::string>> tokenized_messages,
                                        const VocabularyOptions& options);

  [[nodiscard]] std::size_t Size() const noexcept { return words_.size(); }
  [[nodiscard]] const std::vector<std::string>& Words() const noexcept { return words_; }
  [[nodiscard]] std::optional<std::size_t> IndexOf(const std::string& word) const;

 private:
  std::vector<std::string> words_;
  std::unordered_map<std::string, std::size_t> index_of_word_;
};

}

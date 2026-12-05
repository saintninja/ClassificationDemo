#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace classification {

struct TokenizerOptions {
  std::size_t min_token_length = 1;
  bool lowercase = true;
  bool keep_numbers = true;
};

class Tokenizer {
 public:
  explicit Tokenizer(TokenizerOptions options = {});

  [[nodiscard]] std::vector<std::string> Tokenize(std::string_view message) const;

 private:
  TokenizerOptions options_;
};

}

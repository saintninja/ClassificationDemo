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

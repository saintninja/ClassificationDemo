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
#include "classification/text/tokenizer.hpp"

#include <optional>

namespace classification {

namespace {

constexpr char32_t kInvalidCodePoint = 0xFFFFFFFF;

char32_t DecodeNextCodePoint(std::string_view text, std::size_t& position) {
  const auto first = static_cast<unsigned char>(text[position]);
  std::size_t length = 1;
  char32_t code_point = first;
  if (first >= 0xF0 && first <= 0xF4) {
    length = 4;
    code_point = first & 0x07U;
  } else if (first >= 0xE0) {
    length = 3;
    code_point = first & 0x0FU;
  } else if (first >= 0xC2) {
    length = 2;
    code_point = first & 0x1FU;
  } else if (first >= 0x80) {
    ++position;
    return kInvalidCodePoint;
  }
  if (position + length > text.size()) {
    ++position;
    return kInvalidCodePoint;
  }
  for (std::size_t offset = 1; offset < length; ++offset) {
    const auto continuation = static_cast<unsigned char>(text[position + offset]);
    if ((continuation & 0xC0U) != 0x80U) {
      ++position;
      return kInvalidCodePoint;
    }
    code_point = (code_point << 6U) | (continuation & 0x3FU);
  }
  position += length;
  return code_point;
}

void AppendUtf8(std::string& target, char32_t code_point) {
  if (code_point < 0x80) {
    target.push_back(static_cast<char>(code_point));
  } else if (code_point < 0x800) {
    target.push_back(static_cast<char>(0xC0U | (code_point >> 6U)));
    target.push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  } else if (code_point < 0x10000) {
    target.push_back(static_cast<char>(0xE0U | (code_point >> 12U)));
    target.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3FU)));
    target.push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  } else {
    target.push_back(static_cast<char>(0xF0U | (code_point >> 18U)));
    target.push_back(static_cast<char>(0x80U | ((code_point >> 12U) & 0x3FU)));
    target.push_back(static_cast<char>(0x80U | ((code_point >> 6U) & 0x3FU)));
    target.push_back(static_cast<char>(0x80U | (code_point & 0x3FU)));
  }
}

bool IsDigit(char32_t code_point) { return code_point >= U'0' && code_point <= U'9'; }

bool IsLetter(char32_t code_point) {
  const bool latin = (code_point >= U'a' && code_point <= U'z') || (code_point >= U'A' && code_point <= U'Z');
  const bool latin_supplement = code_point >= 0xC0 && code_point <= 0xFF && code_point != 0xD7 &&
                                code_point != 0xF7;
  const bool cyrillic = code_point >= 0x400 && code_point <= 0x4FF;
  return latin || latin_supplement || cyrillic;
}

char32_t Lowered(char32_t code_point) {
  if (code_point >= U'A' && code_point <= U'Z') return code_point + 0x20;
  if (code_point >= 0xC0 && code_point <= 0xDE && code_point != 0xD7) return code_point + 0x20;
  if (code_point >= 0x410 && code_point <= 0x42F) return code_point + 0x20;
  if (code_point >= 0x400 && code_point <= 0x40F) return code_point + 0x50;
  return code_point;
}

}

Tokenizer::Tokenizer(TokenizerOptions options) : options_(options) {}

std::vector<std::string> Tokenizer::Tokenize(std::string_view message) const {
  std::vector<std::string> tokens;
  std::string current;
  std::size_t current_length = 0;

  const auto finish_token = [&] {
    if (current_length >= options_.min_token_length && !current.empty()) {
      tokens.push_back(current);
    }
    current.clear();
    current_length = 0;
  };

  std::size_t position = 0;
  while (position < message.size()) {
    const char32_t code_point = DecodeNextCodePoint(message, position);
    const bool is_word_symbol =
        code_point != kInvalidCodePoint &&
        (IsLetter(code_point) || (options_.keep_numbers && IsDigit(code_point)));
    if (!is_word_symbol) {
      finish_token();
      continue;
    }
    AppendUtf8(current, options_.lowercase ? Lowered(code_point) : code_point);
    ++current_length;
  }
  finish_token();
  return tokens;
}

}

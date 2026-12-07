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
#include "classification/data/class_encoder.hpp"

#include <algorithm>

namespace classification {

ClassEncoder::ClassEncoder(std::span<const std::string> label_texts)
    : names_(label_texts.begin(), label_texts.end()) {
  std::ranges::sort(names_);
  names_.erase(std::ranges::unique(names_).begin(), names_.end());
}

std::optional<std::size_t> ClassEncoder::IndexOf(std::string_view name) const {
  const auto position = std::ranges::lower_bound(names_, name);
  if (position == names_.end() || *position != name) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(position - names_.begin());
}

std::vector<int> ClassEncoder::Encode(std::span<const std::string> label_texts) const {
  std::vector<int> classes;
  classes.reserve(label_texts.size());
  for (const std::string& text : label_texts) {
    classes.push_back(static_cast<int>(*IndexOf(text)));
  }
  return classes;
}

}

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

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace classification {

class ClassEncoder {
 public:
  explicit ClassEncoder(std::span<const std::string> label_texts);

  [[nodiscard]] std::size_t ClassCount() const noexcept { return names_.size(); }
  [[nodiscard]] const std::vector<std::string>& Names() const noexcept { return names_; }
  [[nodiscard]] std::optional<std::size_t> IndexOf(std::string_view name) const;
  [[nodiscard]] std::vector<int> Encode(std::span<const std::string> label_texts) const;

 private:
  std::vector<std::string> names_;
};

}

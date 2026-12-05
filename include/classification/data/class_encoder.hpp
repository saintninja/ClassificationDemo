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

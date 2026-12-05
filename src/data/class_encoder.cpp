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

#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "classification/classifiers/classifier.hpp"
#include "classification/core/result.hpp"

namespace classification {

[[nodiscard]] Result<void> WritePredictions(const std::filesystem::path& path,
                                            const std::vector<std::string>& class_names,
                                            std::span<const int> true_classes,
                                            const std::vector<Prediction>& predictions);

}

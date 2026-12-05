#pragma once

#include <span>

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/neighbor_search.hpp"
#include "classification/classifiers/neighbor_weights.hpp"
#include "classification/classifiers/window_kernels.hpp"

namespace classification {

[[nodiscard]] Prediction VoteByNeighbors(std::span<const Neighbor> neighbors,
                                         std::span<const int> training_classes,
                                         std::size_t class_count, const NeighborWeight& weight);

[[nodiscard]] Prediction VoteByWindow(std::span<const double> distances,
                                      std::span<const int> training_classes,
                                      std::span<const double> class_priors, const WindowKernel& kernel,
                                      double window_width);

[[nodiscard]] std::vector<double> ClassPriors(std::span<const int> training_classes,
                                              std::size_t class_count);

}

#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <vector>

#include "classification/core/matrix.hpp"

namespace classification {

struct Prediction {
  int predicted_class = 0;
  std::vector<double> class_probabilities;
  bool used_fallback = false;
};

class Classifier {
 public:
  virtual ~Classifier() = default;

  virtual void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) = 0;
  [[nodiscard]] virtual Prediction Predict(Point object) const = 0;
  [[nodiscard]] virtual std::string Describe() const = 0;
};

[[nodiscard]] std::vector<Prediction> PredictAll(const Classifier& classifier, const Matrix& objects,
                                                 std::size_t thread_count);

}

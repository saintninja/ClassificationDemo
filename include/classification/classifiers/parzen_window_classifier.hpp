#pragma once

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/window_kernels.hpp"
#include "classification/distance/distance_metric.hpp"

namespace classification {

class ParzenWindowClassifier final : public Classifier {
 public:
  ParzenWindowClassifier(WindowKernelPtr kernel, WindowWidthPtr width, MetricPtr metric);

  void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) override;
  [[nodiscard]] Prediction Predict(Point object) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  WindowKernelPtr kernel_;
  WindowWidthPtr width_;
  MetricPtr metric_;
  Matrix training_features_;
  std::vector<int> training_classes_;
  std::vector<double> class_priors_;
};

}

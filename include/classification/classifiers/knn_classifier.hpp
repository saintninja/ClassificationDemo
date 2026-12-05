#pragma once

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/neighbor_weights.hpp"
#include "classification/distance/distance_metric.hpp"

namespace classification {

class KnnClassifier final : public Classifier {
 public:
  KnnClassifier(std::size_t neighbor_count, MetricPtr metric, NeighborWeightPtr weight);

  void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) override;
  [[nodiscard]] Prediction Predict(Point object) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  std::size_t neighbor_count_;
  MetricPtr metric_;
  NeighborWeightPtr weight_;
  Matrix training_features_;
  std::vector<int> training_classes_;
  std::size_t class_count_ = 0;
};

}

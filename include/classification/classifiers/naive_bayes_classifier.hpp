#pragma once

#include <memory>

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/likelihood_models.hpp"

namespace classification {

class NaiveBayesClassifier final : public Classifier {
 public:
  explicit NaiveBayesClassifier(std::unique_ptr<LikelihoodModel> likelihood);

  void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) override;
  [[nodiscard]] Prediction Predict(Point object) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  std::unique_ptr<LikelihoodModel> likelihood_;
  std::vector<double> log_priors_;
};

}

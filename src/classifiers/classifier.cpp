#include "classification/classifiers/classifier.hpp"

#include "classification/core/parallel.hpp"

namespace classification {

std::vector<Prediction> PredictAll(const Classifier& classifier, const Matrix& objects,
                                   std::size_t thread_count) {
  std::vector<Prediction> predictions(objects.RowCount());
  ParallelForRanges(objects.RowCount(), thread_count, [&](std::size_t begin, std::size_t end) {
    for (std::size_t object = begin; object < end; ++object) {
      predictions[object] = classifier.Predict(objects.Row(object));
    }
  });
  return predictions;
}

}

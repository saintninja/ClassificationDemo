#include "classification/distance/cosine_distance.hpp"

#include <algorithm>
#include <cmath>

namespace classification {

double CosineDistance::Distance(Point first, Point second) const {
  double dot_product = 0.0;
  double first_norm_squared = 0.0;
  double second_norm_squared = 0.0;
  for (std::size_t feature = 0; feature < first.size(); ++feature) {
    dot_product += first[feature] * second[feature];
    first_norm_squared += first[feature] * first[feature];
    second_norm_squared += second[feature] * second[feature];
  }
  if (first_norm_squared == 0.0 || second_norm_squared == 0.0) {
    return first_norm_squared == second_norm_squared ? 0.0 : 1.0;
  }
  const double cosine = dot_product / std::sqrt(first_norm_squared * second_norm_squared);
  return std::max(0.0, 1.0 - cosine);
}

}

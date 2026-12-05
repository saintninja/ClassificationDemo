#include "classification/distance/chebyshev_distance.hpp"

#include <algorithm>
#include <cmath>

namespace classification {

double ChebyshevDistance::Distance(Point first, Point second) const {
  double largest_difference = 0.0;
  for (std::size_t feature = 0; feature < first.size(); ++feature) {
    largest_difference = std::max(largest_difference, std::abs(first[feature] - second[feature]));
  }
  return largest_difference;
}

}

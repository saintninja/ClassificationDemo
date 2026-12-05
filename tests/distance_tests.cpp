#include <cmath>
#include <vector>

#include "classification/distance/chebyshev_distance.hpp"
#include "classification/distance/cosine_distance.hpp"
#include "classification/distance/euclidean_distance.hpp"
#include "classification/distance/mahalanobis_distance.hpp"
#include "classification/distance/manhattan_distance.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

const std::vector<double> kOrigin{0.0, 0.0};
const std::vector<double> kThreeMinusFour{3.0, -4.0};

void ElementaryDistances() {
  ExpectNear(EuclideanDistance().Distance(kOrigin, kThreeMinusFour), 5.0, 1e-12, "euclidean");
  ExpectNear(ManhattanDistance().Distance(kOrigin, kThreeMinusFour), 7.0, 1e-12, "manhattan");
  ExpectNear(ChebyshevDistance().Distance(kOrigin, kThreeMinusFour), 4.0, 1e-12, "chebyshev");
}

void CosineDistanceHandlesAnglesAndZeroVectors() {
  const CosineDistance cosine;
  ExpectNear(cosine.Distance(std::vector<double>{1, 0}, std::vector<double>{0, 1}), 1.0, 1e-12, "orthogonal");
  ExpectNear(cosine.Distance(std::vector<double>{1, 1}, std::vector<double>{2, 2}), 0.0, 1e-12, "parallel");
  ExpectNear(cosine.Distance(kOrigin, kOrigin), 0.0, 1e-12, "two zero vectors");
  ExpectNear(cosine.Distance(kOrigin, std::vector<double>{1, 0}), 1.0, 1e-12, "one zero vector");
}

void MahalanobisDistanceUsesCovariance() {
  Matrix data;
  for (const auto& row : {std::vector<double>{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) {
    data.AppendRow(row);
  }
  const MahalanobisDistance metric = MahalanobisDistance::FitTo(data);
  ExpectNear(metric.Distance(std::vector<double>{1.0, 0.0}, kOrigin), std::sqrt(1.5), 1e-6, "fitted mahalanobis");
}

}

void AddDistanceTests(TestSuite& suite) {
  suite.Add("euclidean, manhattan and chebyshev distances", ElementaryDistances);
  suite.Add("cosine distance handles angles and zero vectors", CosineDistanceHandlesAnglesAndZeroVectors);
  suite.Add("mahalanobis distance uses the covariance of the data", MahalanobisDistanceUsesCovariance);
}

}

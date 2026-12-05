#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace classification {

struct NeighborContext {
  double nearest_distance;
  double farthest_distance;
  std::size_t rank;
  std::size_t neighbor_count;
};

class NeighborWeight {
 public:
  virtual ~NeighborWeight() = default;

  [[nodiscard]] virtual double Weight(double distance, const NeighborContext& context) const = 0;
  [[nodiscard]] virtual std::string Name() const = 0;
};

using NeighborWeightPtr = std::shared_ptr<const NeighborWeight>;

class UniformWeight final : public NeighborWeight {
 public:
  [[nodiscard]] double Weight(double distance, const NeighborContext& context) const override;
  [[nodiscard]] std::string Name() const override { return "uniform"; }
};

class InverseDistanceWeight final : public NeighborWeight {
 public:
  [[nodiscard]] double Weight(double distance, const NeighborContext& context) const override;
  [[nodiscard]] std::string Name() const override { return "inverse"; }
};

class InverseSquareDistanceWeight final : public NeighborWeight {
 public:
  [[nodiscard]] double Weight(double distance, const NeighborContext& context) const override;
  [[nodiscard]] std::string Name() const override { return "inverse-square"; }
};

class GaussianWeight final : public NeighborWeight {
 public:
  [[nodiscard]] double Weight(double distance, const NeighborContext& context) const override;
  [[nodiscard]] std::string Name() const override { return "gaussian"; }
};

class DudaniWeight final : public NeighborWeight {
 public:
  [[nodiscard]] double Weight(double distance, const NeighborContext& context) const override;
  [[nodiscard]] std::string Name() const override { return "dudani"; }
};

class RankWeight final : public NeighborWeight {
 public:
  [[nodiscard]] double Weight(double distance, const NeighborContext& context) const override;
  [[nodiscard]] std::string Name() const override { return "rank"; }
};

enum class WeightKind { kUniform, kInverse, kInverseSquare, kGaussian, kDudani, kRank };

[[nodiscard]] std::optional<WeightKind> ParseWeightKind(std::string_view name);
[[nodiscard]] NeighborWeightPtr MakeWeight(WeightKind kind);

}

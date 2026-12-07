// ClussificationDemo - pure C++ library for demo classification algos
// Copyright (C) 2026 Stanislav Furmavnin (GitHub: saintninja)
// SPDX-License-Identifier: LicenseRef-EIL-1.0
//
// This program is licensed under the Educational Integrity License (EIL) v1.0.
// You may use, modify, and distribute this file strictly for Permitted Uses
// (commercial or personal non-evaluated projects).
//
// ANY USE FOR ACADEMIC WORK OR SUBMISSION FOR CREDIT IS STRICTLY PROHIBITED.
// Any modification or redistribution must retain this license under Copyleft terms.
//
// See the full LICENSE file in the repository root for terms and conditions.
#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace classification {

class WindowKernel {
 public:
  virtual ~WindowKernel() = default;

  [[nodiscard]] virtual double Weight(double scaled_distance) const = 0;
  [[nodiscard]] virtual std::string Name() const = 0;
};

using WindowKernelPtr = std::shared_ptr<const WindowKernel>;

class RectangularKernel final : public WindowKernel {
 public:
  [[nodiscard]] double Weight(double scaled_distance) const override;
  [[nodiscard]] std::string Name() const override { return "rectangular"; }
};

class TriangularKernel final : public WindowKernel {
 public:
  [[nodiscard]] double Weight(double scaled_distance) const override;
  [[nodiscard]] std::string Name() const override { return "triangular"; }
};

class EpanechnikovKernel final : public WindowKernel {
 public:
  [[nodiscard]] double Weight(double scaled_distance) const override;
  [[nodiscard]] std::string Name() const override { return "epanechnikov"; }
};

class QuarticKernel final : public WindowKernel {
 public:
  [[nodiscard]] double Weight(double scaled_distance) const override;
  [[nodiscard]] std::string Name() const override { return "quartic"; }
};

class GaussianKernel final : public WindowKernel {
 public:
  [[nodiscard]] double Weight(double scaled_distance) const override;
  [[nodiscard]] std::string Name() const override { return "gaussian"; }
};

enum class KernelKind { kRectangular, kTriangular, kEpanechnikov, kQuartic, kGaussian };

[[nodiscard]] std::optional<KernelKind> ParseKernelKind(std::string_view name);
[[nodiscard]] WindowKernelPtr MakeKernel(KernelKind kind);

class WindowWidth {
 public:
  virtual ~WindowWidth() = default;

  [[nodiscard]] virtual double Width(std::span<const double> distances) const = 0;
  [[nodiscard]] virtual std::string Describe() const = 0;
};

using WindowWidthPtr = std::shared_ptr<const WindowWidth>;

class FixedWindowWidth final : public WindowWidth {
 public:
  explicit FixedWindowWidth(double width);

  [[nodiscard]] double Width(std::span<const double> distances) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  double width_;
};

class NeighborDistanceWindowWidth final : public WindowWidth {
 public:
  explicit NeighborDistanceWindowWidth(std::size_t neighbor_count);

  [[nodiscard]] double Width(std::span<const double> distances) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  std::size_t neighbor_count_;
};

}

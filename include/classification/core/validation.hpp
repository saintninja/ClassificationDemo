#pragma once

#include <stdexcept>

#include "classification/core/matrix.hpp"

namespace classification {

inline void RequireNonEmpty(const Matrix& data) {
  if (data.IsEmpty() || data.ColumnCount() == 0) {
    throw std::invalid_argument("dataset must contain at least one object and one feature");
  }
}

}

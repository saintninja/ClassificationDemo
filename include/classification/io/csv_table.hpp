#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "classification/core/result.hpp"

namespace classification {

struct CsvFormat {
  char delimiter = ',';
  bool has_header = true;
};

struct CsvTable {
  std::vector<std::string> header;
  std::vector<std::vector<std::string>> rows;

  [[nodiscard]] std::optional<std::size_t> ColumnIndex(std::string_view name) const;
};

[[nodiscard]] Result<CsvTable> ReadCsv(const std::filesystem::path& path, const CsvFormat& format = {});
[[nodiscard]] Result<void> WriteCsv(const std::filesystem::path& path, const CsvTable& table,
                                    char delimiter = ',');

}

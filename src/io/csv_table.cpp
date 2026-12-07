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
#include "classification/io/csv_table.hpp"

#include <algorithm>
#include <format>
#include <fstream>
#include <iterator>

namespace classification {

namespace {

constexpr std::string_view kByteOrderMark = "\xEF\xBB\xBF";

std::string TrimmedCopy(std::string_view text) {
  constexpr std::string_view kWhitespace = " \t\r\n";
  const std::size_t first = text.find_first_not_of(kWhitespace);
  if (first == std::string_view::npos) {
    return {};
  }
  const std::size_t last = text.find_last_not_of(kWhitespace);
  return std::string(text.substr(first, last - first + 1));
}

class RecordParser {
 public:
  RecordParser(std::string_view content, char delimiter) : content_(content), delimiter_(delimiter) {}

  [[nodiscard]] bool AtEnd() const { return position_ >= content_.size(); }

  std::vector<std::string> NextRecord() {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;
    bool field_was_quoted = false;
    while (position_ < content_.size()) {
      const char symbol = content_[position_++];
      if (in_quotes) {
        if (symbol == '"') {
          if (position_ < content_.size() && content_[position_] == '"') {
            field.push_back('"');
            ++position_;
          } else {
            in_quotes = false;
          }
        } else {
          field.push_back(symbol);
        }
      } else if (symbol == '"' && field.empty() && !field_was_quoted) {
        in_quotes = true;
        field_was_quoted = true;
      } else if (symbol == delimiter_) {
        fields.push_back(FinishField(field, field_was_quoted));
        field.clear();
        field_was_quoted = false;
      } else if (symbol == '\n') {
        break;
      } else if (symbol != '\r') {
        field.push_back(symbol);
      }
    }
    fields.push_back(FinishField(field, field_was_quoted));
    return fields;
  }

 private:
  static std::string FinishField(const std::string& field, bool was_quoted) {
    return was_quoted ? field : TrimmedCopy(field);
  }

  std::string_view content_;
  char delimiter_;
  std::size_t position_ = 0;
};

bool IsBlankRecord(const std::vector<std::string>& record) {
  return record.size() == 1 && record.front().empty();
}

std::string QuotedIfNeeded(const std::string& field, char delimiter) {
  const bool needs_quotes = field.find_first_of(std::string{delimiter, '"', '\n', '\r'}) != std::string::npos;
  if (!needs_quotes) {
    return field;
  }
  std::string quoted = "\"";
  for (const char symbol : field) {
    if (symbol == '"') {
      quoted.push_back('"');
    }
    quoted.push_back(symbol);
  }
  quoted.push_back('"');
  return quoted;
}

}

std::optional<std::size_t> CsvTable::ColumnIndex(std::string_view name) const {
  const auto position = std::ranges::find(header, name);
  if (position == header.end()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(position - header.begin());
}

Result<CsvTable> ReadCsv(const std::filesystem::path& path, const CsvFormat& format) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return Failure(std::format("cannot open '{}' for reading", path.string()));
  }
  std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (content.starts_with(kByteOrderMark)) {
    content.erase(0, kByteOrderMark.size());
  }

  CsvTable table;
  RecordParser parser(content, format.delimiter);
  std::size_t record_number = 0;
  bool header_pending = format.has_header;
  while (!parser.AtEnd()) {
    std::vector<std::string> record = parser.NextRecord();
    ++record_number;
    if (IsBlankRecord(record)) {
      continue;
    }
    if (table.header.empty()) {
      if (header_pending) {
        table.header = std::move(record);
        header_pending = false;
        continue;
      }
      for (std::size_t column = 0; column < record.size(); ++column) {
        table.header.push_back(std::format("column{}", column + 1));
      }
    }
    if (record.size() != table.header.size()) {
      return Failure(std::format("record {} has {} fields, expected {}", record_number,
                                 record.size(), table.header.size()));
    }
    table.rows.push_back(std::move(record));
  }

  if (table.header.empty()) {
    return Failure(std::format("'{}' is empty", path.string()));
  }
  return table;
}

Result<void> WriteCsv(const std::filesystem::path& path, const CsvTable& table, char delimiter) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    return Failure(std::format("cannot open '{}' for writing", path.string()));
  }
  const auto write_row = [&](const std::vector<std::string>& row) {
    for (std::size_t column = 0; column < row.size(); ++column) {
      output << (column == 0 ? "" : std::string(1, delimiter)) << QuotedIfNeeded(row[column], delimiter);
    }
    output << '\n';
  };
  write_row(table.header);
  for (const auto& row : table.rows) {
    write_row(row);
  }
  if (!output) {
    return Failure(std::format("failed while writing '{}'", path.string()));
  }
  return {};
}

}

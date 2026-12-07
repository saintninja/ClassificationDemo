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
#include <filesystem>
#include <fstream>
#include <string>

#include "classification/app/command_line.hpp"
#include "classification/io/csv_table.hpp"
#include "test_support.hpp"

namespace classification::tests {

namespace {

std::filesystem::path WriteTemporaryFile(const std::string& name, const std::string& content) {
  const auto path = std::filesystem::temp_directory_path() / name;
  std::ofstream(path, std::ios::binary) << content;
  return path;
}

void CsvReaderHandlesQuotedFields() {
  const auto path = WriteTemporaryFile(
      "classification_quotes.csv",
      "label,message\r\nspam,\"Win, win, WIN!\"\r\nham,\"He said \"\"hi\"\"\"\r\nham,\"two\nlines\"\r\n");
  const CsvTable table = ValueOrFail(ReadCsv(path), "file must be readable");
  Expect(table.rows.size() == 3, "three records");
  Expect(table.rows[0][1] == "Win, win, WIN!", "comma inside quotes");
  Expect(table.rows[1][1] == "He said \"hi\"", "doubled quotes");
  Expect(table.rows[2][1] == "two\nlines", "newline inside quotes");
}

void CsvReaderHandlesBomDelimiterAndMissingHeader() {
  const auto path = WriteTemporaryFile("classification_tab.tsv", "\xEF\xBB\xBF" "ham\tsee you\nspam\twin now\n");
  const CsvTable table = ValueOrFail(ReadCsv(path, {.delimiter = '\t', .has_header = false}), "file must be readable");
  Expect(table.header == std::vector<std::string>({"column1", "column2"}), "generated header");
  Expect(table.rows.size() == 2 && table.rows[0][0] == "ham", "rows are kept");
}

void CsvReaderReportsRaggedRecords() {
  const auto path = WriteTemporaryFile("classification_ragged.csv", "a,b\n1,2,3\n");
  Expect(!ReadCsv(path).has_value(), "ragged record is an error");
}

void CsvWriterQuotesSpecialCharacters() {
  CsvTable table;
  table.header = {"text", "label"};
  table.rows = {{"a, b", "x"}, {"say \"hi\"", "y"}};
  const auto path = std::filesystem::temp_directory_path() / "classification_roundtrip.csv";
  Expect(WriteCsv(path, table).has_value(), "writing succeeds");
  const CsvTable read_back = ValueOrFail(ReadCsv(path), "round trip");
  Expect(read_back.rows == table.rows, "round trip keeps fields intact");
}

std::vector<std::string_view> Base() {
  return {"--train", "a.csv", "--labels", "y", "--columns", "x1,x2", "--test-fraction", "0.3"};
}

Result<RunConfiguration> Parse(std::vector<std::string_view> arguments, std::vector<std::string_view> extra) {
  arguments.insert(arguments.end(), extra.begin(), extra.end());
  return ParseCommandLine(arguments);
}

void CommandLineParsesFullConfiguration() {
  const auto configuration = Parse({"--train", "a.csv", "--test", "b.csv", "--labels", "label", "--text-column", "msg"},
                                   {"--algorithm", "parzen", "--window-shape", "round", "--kernel", "gaussian",
                                    "--window-mode", "adaptive", "--k", "7", "--delimiter", "tab", "--no-header",
                                    "--seed", "9", "--threads", "2", "--max-features", "500"});
  Expect(configuration.has_value(), "valid arguments must parse");
  Expect(configuration->algorithm == AlgorithmKind::kParzen && *configuration->kernel == KernelKind::kGaussian, "algorithm");
  Expect(*configuration->window_shape == WindowShape::kRound && *configuration->neighbor_count == 7, "window");
  Expect(configuration->csv_format.delimiter == '\t' && !configuration->csv_format.has_header, "csv format");
  Expect(configuration->vocabulary.max_words == 500 && configuration->seed == 9, "numbers");
}

void CommandLineRequiresDataOptions() {
  Expect(!Parse({"--labels", "y", "--columns", "x"}, {"--test-fraction", "0.3"}).has_value(), "train is required");
  Expect(!Parse(Base(), {"--test", "b.csv"}).has_value(), "test and test-fraction are exclusive");
  Expect(!ParseCommandLine(std::vector<std::string_view>{"--train", "a", "--labels", "y", "--columns", "x"}).has_value(),
         "a test source is required");
  Expect(!Parse(Base(), {"--text-column", "msg"}).has_value(), "columns and text column are exclusive");
  Expect(!Parse({"--train", "a", "--labels", "y", "--text-column", "m", "--test-fraction", "0.2"}, {"--standardize"}).has_value(),
         "standardize is numeric only");
}

void CommandLineRejectsOptionsOfOtherAlgorithms() {
  Expect(!Parse(Base(), {"--algorithm", "knn", "--weight", "inverse"}).has_value(), "weight needs wknn");
  Expect(Parse(Base(), {"--algorithm", "wknn", "--weight", "dudani"}).has_value(), "weight with wknn");
  Expect(!Parse(Base(), {"--algorithm", "parzen", "--metric", "cosine"}).has_value(), "parzen uses the window shape");
  Expect(!Parse(Base(), {"--algorithm", "bayes", "--k", "3"}).has_value(), "bayes has no k");
  Expect(!Parse(Base(), {"--algorithm", "parzen", "--window-mode", "adaptive", "--window-width", "1"}).has_value(),
         "adaptive window has no fixed width");
  Expect(!Parse(Base(), {"--algorithm", "parzen", "--k", "3"}).has_value(), "fixed window has no k");
  Expect(!Parse(Base(), {"--algorithm", "knn", "--kernel", "gaussian"}).has_value(), "kernel needs parzen");
}

void CommandLineRejectsBadValues() {
  Expect(!Parse(Base(), {"--bogus", "1"}).has_value(), "unknown option");
  Expect(!Parse(Base(), {"--k", "three"}).has_value(), "non-numeric k");
  Expect(!Parse(Base(), {"--algorithm", "svm"}).has_value(), "unknown algorithm");
  Expect(!Parse(Base(), {"--k"}).has_value(), "missing value");
}

}

void AddInputOutputTests(TestSuite& suite) {
  suite.Add("csv reader handles quoted fields", CsvReaderHandlesQuotedFields);
  suite.Add("csv reader handles BOM, delimiter and missing header", CsvReaderHandlesBomDelimiterAndMissingHeader);
  suite.Add("csv reader reports ragged records", CsvReaderReportsRaggedRecords);
  suite.Add("csv writer quotes special characters", CsvWriterQuotesSpecialCharacters);
  suite.Add("command line parses full configuration", CommandLineParsesFullConfiguration);
  suite.Add("command line requires data options", CommandLineRequiresDataOptions);
  suite.Add("command line rejects options of other algorithms", CommandLineRejectsOptionsOfOtherAlgorithms);
  suite.Add("command line rejects bad values", CommandLineRejectsBadValues);
}

}

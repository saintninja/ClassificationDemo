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
#include "classification/app/command_line.hpp"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>

namespace classification {

namespace {

using OptionHandler = std::function<Result<void>(std::string_view)>;

template <std::integral Integer>
Result<Integer> ParseInteger(std::string_view option, std::string_view text) {
  Integer value{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    return Failure(std::format("option {} expects an integer, got '{}'", option, text));
  }
  return value;
}

Result<double> ParseReal(std::string_view option, std::string_view text) {
  const std::string copy(text);
  char* parsed_end = nullptr;
  const double value = std::strtod(copy.c_str(), &parsed_end);
  if (copy.empty() || parsed_end != copy.c_str() + copy.size() || !std::isfinite(value)) {
    return Failure(std::format("option {} expects a number, got '{}'", option, text));
  }
  return value;
}

std::vector<std::string> SplitByComma(std::string_view text) {
  std::vector<std::string> parts;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t comma = text.find(',', start);
    const std::size_t end = comma == std::string_view::npos ? text.size() : comma;
    parts.emplace_back(text.substr(start, end - start));
    start = end + 1;
  }
  return parts;
}

template <typename Target, typename Value>
Result<void> Store(Target& target, Result<Value> parsed) {
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  target = *parsed;
  return {};
}

template <typename Kind>
Result<void> StoreKind(std::optional<Kind>& target, std::string_view option, std::string_view text,
                       std::optional<Kind> (*parse)(std::string_view)) {
  const std::optional<Kind> kind = parse(text);
  if (!kind) {
    return Failure(std::format("unknown value '{}' for option {}", text, option));
  }
  target = kind;
  return {};
}

std::optional<AlgorithmKind> ParseAlgorithmKind(std::string_view name) {
  if (name == "knn") return AlgorithmKind::kKnn;
  if (name == "wknn") return AlgorithmKind::kWeightedKnn;
  if (name == "parzen") return AlgorithmKind::kParzen;
  if (name == "bayes") return AlgorithmKind::kNaiveBayes;
  return std::nullopt;
}

Result<char> ParseDelimiter(std::string_view text) {
  if (text == "tab" || text == "\\t") return '\t';
  if (text == "comma") return ',';
  if (text == "semicolon") return ';';
  if (text.size() == 1) return text.front();
  return Failure(std::format("option --delimiter expects one character, 'tab', 'comma' or 'semicolon', got '{}'", text));
}

std::map<std::string_view, OptionHandler> BuildHandlers(RunConfiguration& configuration) {
  const auto assign_text = [](auto& target) {
    return [&target](std::string_view value) -> Result<void> {
      target = std::string(value);
      return {};
    };
  };
  const auto assign_path = [](auto& target) {
    return [&target](std::string_view value) -> Result<void> {
      target = std::filesystem::path(std::string(value));
      return {};
    };
  };

  return {
      {"--train", assign_path(configuration.train_path)},
      {"--test", assign_path(configuration.test_path)},
      {"--output", assign_path(configuration.predictions_path)},
      {"--labels", assign_text(configuration.label_column)},
      {"--text-column", assign_text(configuration.text_column)},
      {"--positive-class", assign_text(configuration.positive_class)},
      {"--columns", [&](std::string_view value) -> Result<void> {
         configuration.feature_columns = SplitByComma(value);
         return {};
       }},
      {"--delimiter", [&](std::string_view value) {
         return Store(configuration.csv_format.delimiter, ParseDelimiter(value));
       }},
      {"--test-fraction", [&](std::string_view value) {
         return Store(configuration.test_fraction, ParseReal("--test-fraction", value));
       }},
      {"--seed", [&](std::string_view value) {
         return Store(configuration.seed, ParseInteger<std::uint64_t>("--seed", value));
       }},
      {"--threads", [&](std::string_view value) {
         return Store(configuration.thread_count, ParseInteger<std::size_t>("--threads", value));
       }},
      {"--min-token-length", [&](std::string_view value) {
         return Store(configuration.tokenizer.min_token_length, ParseInteger<std::size_t>("--min-token-length", value));
       }},
      {"--min-doc-freq", [&](std::string_view value) {
         return Store(configuration.vocabulary.min_document_frequency, ParseInteger<std::size_t>("--min-doc-freq", value));
       }},
      {"--max-features", [&](std::string_view value) {
         return Store(configuration.vocabulary.max_words, ParseInteger<std::size_t>("--max-features", value));
       }},
      {"--algorithm", [&](std::string_view value) -> Result<void> {
         const auto kind = ParseAlgorithmKind(value);
         if (!kind) {
           return Failure(std::format("unknown value '{}' for option --algorithm", value));
         }
         configuration.algorithm = *kind;
         return {};
       }},
      {"--metric", [&](std::string_view value) { return StoreKind(configuration.metric, "--metric", value, ParseMetricKind); }},
      {"--k", [&](std::string_view value) {
         return Store(configuration.neighbor_count, ParseInteger<std::size_t>("--k", value));
       }},
      {"--k-max", [&](std::string_view value) {
         return Store(configuration.max_neighbors, ParseInteger<std::size_t>("--k-max", value));
       }},
      {"--folds", [&](std::string_view value) {
         return Store(configuration.fold_count, ParseInteger<std::size_t>("--folds", value));
       }},
      {"--cv-score", [&](std::string_view value) -> Result<void> {
         const auto kind = ParseScoreKind(value);
         if (!kind) {
           return Failure(std::format("unknown value '{}' for option --cv-score", value));
         }
         configuration.cv_score = *kind;
         return {};
       }},
      {"--tuning-sample", [&](std::string_view value) {
         return Store(configuration.tuning_sample_size, ParseInteger<std::size_t>("--tuning-sample", value));
       }},
      {"--weight", [&](std::string_view value) { return StoreKind(configuration.weight, "--weight", value, ParseWeightKind); }},
      {"--kernel", [&](std::string_view value) { return StoreKind(configuration.kernel, "--kernel", value, ParseKernelKind); }},
      {"--window-shape", [&](std::string_view value) {
         return StoreKind(configuration.window_shape, "--window-shape", value, ParseWindowShape);
       }},
      {"--window-mode", [&](std::string_view value) {
         return StoreKind(configuration.window_mode, "--window-mode", value, ParseWindowMode);
       }},
      {"--window-width", [&](std::string_view value) {
         return Store(configuration.window_width, ParseReal("--window-width", value));
       }},
      {"--width-min", [&](std::string_view value) {
         return Store(configuration.width_min, ParseReal("--width-min", value));
       }},
      {"--width-max", [&](std::string_view value) {
         return Store(configuration.width_max, ParseReal("--width-max", value));
       }},
      {"--width-optimizer", [&](std::string_view value) {
         return StoreKind(configuration.width_optimizer, "--width-optimizer", value, ParseOptimizerKind);
       }},
      {"--nb-model", [&](std::string_view value) {
         return StoreKind(configuration.likelihood, "--nb-model", value, ParseLikelihoodKind);
       }},
      {"--smoothing", [&](std::string_view value) {
         return Store(configuration.smoothing, ParseReal("--smoothing", value));
       }},
  };
}

Result<void> RejectUnless(bool allowed, std::string_view option, std::string_view algorithms) {
  if (!allowed) {
    return Failure(std::format("option {} is used only with {}", option, algorithms));
  }
  return {};
}

Result<void> ValidateAlgorithmOptions(const RunConfiguration& c) {
  const bool is_knn = c.algorithm == AlgorithmKind::kKnn || c.algorithm == AlgorithmKind::kWeightedKnn;
  const bool is_parzen = c.algorithm == AlgorithmKind::kParzen;
  const bool is_bayes = c.algorithm == AlgorithmKind::kNaiveBayes;

  const std::vector<std::pair<bool, std::pair<std::string_view, std::string_view>>> rules{
      {!c.weight || c.algorithm == AlgorithmKind::kWeightedKnn, {"--weight", "--algorithm wknn"}},
      {!c.kernel || is_parzen, {"--kernel", "--algorithm parzen"}},
      {!c.window_shape || is_parzen, {"--window-shape", "--algorithm parzen"}},
      {!c.window_mode || is_parzen, {"--window-mode", "--algorithm parzen"}},
      {!c.window_width || is_parzen, {"--window-width", "--algorithm parzen"}},
      {!c.width_min || is_parzen, {"--width-min", "--algorithm parzen"}},
      {!c.width_max || is_parzen, {"--width-max", "--algorithm parzen"}},
      {!c.width_optimizer || is_parzen, {"--width-optimizer", "--algorithm parzen"}},
      {!c.likelihood || is_bayes, {"--nb-model", "--algorithm bayes"}},
      {!c.smoothing || is_bayes, {"--smoothing", "--algorithm bayes"}},
      {!c.metric || is_knn, {"--metric", "--algorithm knn or wknn (the Parzen window uses --window-shape)"}},
      {!c.neighbor_count || is_knn || is_parzen, {"--k", "--algorithm knn, wknn or parzen --window-mode adaptive"}},
  };
  for (const auto& [allowed, names] : rules) {
    if (auto checked = RejectUnless(allowed, names.first, names.second); !checked) {
      return checked;
    }
  }

  if (is_parzen) {
    const WindowMode mode = c.window_mode.value_or(WindowMode::kFixed);
    if (mode == WindowMode::kAdaptive && c.window_width) {
      return Failure("option --window-width is used only with --window-mode fixed");
    }
    if (mode == WindowMode::kFixed && c.neighbor_count) {
      return Failure("option --k is used by the Parzen window only with --window-mode adaptive");
    }
  }
  if (c.fold_count < 2) {
    return Failure("option --folds must be at least 2");
  }
  return {};
}

Result<void> ValidateConfiguration(const RunConfiguration& c) {
  if (c.train_path.empty() || c.label_column.empty()) {
    return Failure("options --train and --labels are required");
  }
  if (c.test_path.has_value() == c.test_fraction.has_value()) {
    return Failure("give exactly one of --test <file> and --test-fraction <fraction>");
  }
  if (c.test_fraction && !(*c.test_fraction > 0.0 && *c.test_fraction < 1.0)) {
    return Failure("option --test-fraction must be between 0 and 1 exclusive");
  }
  if (c.feature_columns.empty() == !c.text_column.has_value()) {
    return Failure("give exactly one of --columns <c1,c2,...> and --text-column <column>");
  }
  if (c.text_column && c.standardize_features) {
    return Failure("option --standardize applies to numeric features only");
  }
  return ValidateAlgorithmOptions(c);
}

}

Result<RunConfiguration> ParseCommandLine(std::span<const std::string_view> arguments) {
  RunConfiguration configuration;
  const auto handlers = BuildHandlers(configuration);
  const std::map<std::string_view, std::function<void()>> flags{
      {"--no-header", [&] { configuration.csv_format.has_header = false; }},
      {"--no-shuffle", [&] { configuration.shuffle_before_split = false; }},
      {"--standardize", [&] { configuration.standardize_features = true; }},
      {"--no-lowercase", [&] { configuration.tokenizer.lowercase = false; }},
      {"--no-numbers", [&] { configuration.tokenizer.keep_numbers = false; }},
  };

  for (std::size_t position = 0; position < arguments.size(); ++position) {
    const std::string_view option = arguments[position];
    if (const auto flag = flags.find(option); flag != flags.end()) {
      flag->second();
      continue;
    }
    const auto handler = handlers.find(option);
    if (handler == handlers.end()) {
      return Failure(std::format("unknown option '{}'", option));
    }
    if (position + 1 >= arguments.size()) {
      return Failure(std::format("option {} needs a value", option));
    }
    if (auto stored = handler->second(arguments[++position]); !stored) {
      return std::unexpected(stored.error());
    }
  }

  if (auto valid = ValidateConfiguration(configuration); !valid) {
    return std::unexpected(valid.error());
  }
  return configuration;
}

std::string_view UsageText() {
  return R"(Usage: classification_cli --train <file.csv> (--test <file.csv> | --test-fraction <f>)
                          --labels <column> (--columns <c1,c2,...> | --text-column <column>) [options]

Data:
  --test <file>               separate test file; or
  --test-fraction <f>         0..1: split the --train file into training and test parts (stratified)
  --no-shuffle                keep the file order when splitting (the tail of every class becomes the test part)
  --columns <c1,c2,...>       numeric feature columns          --standardize   z-score the features
  --text-column <column>      message column: words become binary features (1 = the word occurs in the message)
  --delimiter <c>             field separator: a character, tab, comma or semicolon (default comma)
  --no-header                 the file has no header row (columns are named column1, column2, ...)
  --output <file>             write true class, predicted class and class probabilities (input of roc_curve.py)
  --positive-class <name>     class for precision/recall/F-value (default: the second class of a binary task, else macro average)
  --seed <n> (42)   --threads <n> (0 = all cores)

Text features:  --min-token-length <n> (1)  --min-doc-freq <n> (1)  --max-features <n> (0 = all words)
                --no-lowercase  --no-numbers

Algorithm:
  --algorithm knn|wknn|parzen|bayes      (default knn)
  knn, wknn:  --metric euclidean|manhattan|chebyshev|cosine|mahalanobis (euclidean)
              --k <n>                    fixed k; without it k is chosen by cross-validation
              --k-max <n> (25)  --folds <n> (5)  --cv-score accuracy|macro-f1 (accuracy)  --tuning-sample <n> (0 = all)
  wknn:       --weight inverse|inverse-square|gaussian|dudani|rank|uniform (inverse)
  parzen:     --kernel rectangular|triangular|epanechnikov|quartic|gaussian (rectangular)
              --window-shape square|round|diamond|ellipse (square)
              --window-mode fixed|adaptive (fixed)
              fixed:    --window-width <h>   without it the width is optimized by cross-validation
                        --width-optimizer golden|grid (golden)  --width-min <h>  --width-max <h>
              adaptive: --k <n>              the width is the distance to the (k+1)-th neighbor; k by cross-validation if omitted
  bayes:      --nb-model gaussian|bernoulli (bernoulli for text, else gaussian)  --smoothing <a> (1)
)";
}

}

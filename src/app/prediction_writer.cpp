#include "classification/app/prediction_writer.hpp"

#include <format>

#include "classification/io/csv_table.hpp"

namespace classification {

Result<void> WritePredictions(const std::filesystem::path& path,
                              const std::vector<std::string>& class_names,
                              std::span<const int> true_classes,
                              const std::vector<Prediction>& predictions) {
  CsvTable table;
  table.header = {"true", "predicted"};
  for (const std::string& name : class_names) {
    table.header.push_back("score_" + name);
  }
  for (std::size_t object = 0; object < predictions.size(); ++object) {
    std::vector<std::string> row{class_names[static_cast<std::size_t>(true_classes[object])],
                                 class_names[static_cast<std::size_t>(predictions[object].predicted_class)]};
    for (const double probability : predictions[object].class_probabilities) {
      row.push_back(std::format("{:.10g}", probability));
    }
    table.rows.push_back(std::move(row));
  }
  return WriteCsv(path, table);
}

}

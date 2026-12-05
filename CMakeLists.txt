cmake_minimum_required(VERSION 3.20)
project(classification VERSION 1.0.0 LANGUAGES CXX)

set(CLASSIFICATION_CXX_STANDARD 23 CACHE STRING "C++ standard used by the project")
set_property(CACHE CLASSIFICATION_CXX_STANDARD PROPERTY STRINGS 23 26)
option(CLASSIFICATION_BUILD_TESTS "Build the unit tests" ON)
option(CLASSIFICATION_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Threads REQUIRED)

function(classification_configure_target target)
  target_compile_features(${target} PUBLIC cxx_std_${CLASSIFICATION_CXX_STANDARD})
  set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /permissive-)
    if(CLASSIFICATION_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE /WX)
    endif()
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
    if(CLASSIFICATION_WARNINGS_AS_ERRORS)
      target_compile_options(${target} PRIVATE -Werror)
    endif()
  endif()
endfunction()

add_library(classification_lib STATIC
  src/app/classifier_builder.cpp
  src/app/command_line.cpp
  src/app/pipeline.cpp
  src/app/prediction_writer.cpp
  src/app/report_formatter.cpp
  src/app/window_options.cpp
  src/classifiers/classifier.cpp
  src/classifiers/knn_classifier.cpp
  src/classifiers/likelihood_models.cpp
  src/classifiers/naive_bayes_classifier.cpp
  src/classifiers/neighbor_search.cpp
  src/classifiers/neighbor_weights.cpp
  src/classifiers/parzen_window_classifier.cpp
  src/classifiers/voting.cpp
  src/classifiers/window_kernels.cpp
  src/core/cholesky_factor.cpp
  src/core/linear_algebra.cpp
  src/core/matrix.cpp
  src/core/parallel.cpp
  src/data/class_encoder.cpp
  src/data/dataset_split.cpp
  src/data/numeric_feature_extractor.cpp
  src/data/raw_samples.cpp
  src/data/text_feature_extractor.cpp
  src/distance/chebyshev_distance.cpp
  src/distance/cosine_distance.cpp
  src/distance/euclidean_distance.cpp
  src/distance/mahalanobis_distance.cpp
  src/distance/manhattan_distance.cpp
  src/distance/metric_factory.cpp
  src/evaluation/classification_report.cpp
  src/evaluation/confusion_matrix.cpp
  src/io/csv_table.cpp
  src/optimization/scalar_optimizer.cpp
  src/text/binary_bag_of_words.cpp
  src/text/tokenizer.cpp
  src/text/vocabulary.cpp
  src/tuning/cross_validation.cpp
  src/tuning/parameter_tuning.cpp
)
target_include_directories(classification_lib PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(classification_lib PUBLIC Threads::Threads)
classification_configure_target(classification_lib)

add_executable(classification_cli src/main.cpp)
target_link_libraries(classification_cli PRIVATE classification_lib)
classification_configure_target(classification_cli)

install(TARGETS classification_cli RUNTIME DESTINATION bin)

if(CLASSIFICATION_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

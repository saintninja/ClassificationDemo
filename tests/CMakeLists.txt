add_executable(classification_tests
  classifier_tests.cpp
  data_tests.cpp
  distance_tests.cpp
  evaluation_tests.cpp
  input_output_tests.cpp
  main.cpp
  optimization_tests.cpp
  pipeline_tests.cpp
  text_tests.cpp
  tuning_tests.cpp
)
target_link_libraries(classification_tests PRIVATE classification_lib)
target_include_directories(classification_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(classification_tests PRIVATE
  "CLASSIFICATION_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\"")
classification_configure_target(classification_tests)

add_test(NAME classification_tests COMMAND classification_tests)

#include "test_support.hpp"

int main() {
  classification::tests::TestSuite suite;
  classification::tests::AddDistanceTests(suite);
  classification::tests::AddTextTests(suite);
  classification::tests::AddInputOutputTests(suite);
  classification::tests::AddDataTests(suite);
  classification::tests::AddClassifierTests(suite);
  classification::tests::AddEvaluationTests(suite);
  classification::tests::AddOptimizationTests(suite);
  classification::tests::AddTuningTests(suite);
  classification::tests::AddPipelineTests(suite);
  return suite.Run();
}

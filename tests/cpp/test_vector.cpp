#include "../../include/vector.hpp"
#include <cassert>
#include <iostream>
#include <vector>

void test_dot_product() {
  Vector v1({1.0f, 2.0f, 3.0f}, "1");
  Vector v2({4.0f, 5.0f, 6.0f}, "2");

  float dot = v1.dot(v2);
  // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
  assert(std::abs(dot - 32.0f) < 1e-5);
  std::cout << "Dot product test passed!" << std::endl;
}

void test_cosine_similarity() {
  Vector v1({1.0f, 0.0f}, "1");
  Vector v2({0.0f, 1.0f}, "2"); // Orthogonal
  Vector v3({1.0f, 1.0f}, "3"); // 45 degrees

  assert(std::abs(v1.cosine_similarity(v2)) < 1e-5);
  assert(std::abs(v1.cosine_similarity(v1) - 1.0f) < 1e-5);
  assert(v1.cosine_similarity(v3) > 0.7f); // Should be ~0.707

  std::cout << "Cosine similarity test passed!" << std::endl;
}

int main() {
  test_dot_product();
  test_cosine_similarity();
  std::cout << "All Vector tests passed!" << std::endl;
  return 0;
}

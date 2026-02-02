#include "vector.hpp"
#include <limits>

static constexpr float EPSILON = 1e-8f;

Vector::Vector(size_t dimension) : data_(dimension, 0.0f) {}

Vector::Vector(const std::vector<float> &data, const std::string &id)
    : data_(data), id_(id) {}

Vector::Vector(std::vector<float> &&data, std::string &&id)
    : data_(std::move(data)), id_(std::move(id)) {}

float Vector::dot(const Vector &other) const {
  if (dimension() != other.dimension()) {
    throw std::invalid_argument(
        "Vector dimensions must match for dot product. Got " +
        std::to_string(dimension()) + " and " +
        std::to_string(other.dimension()) + ".");
  }

  const float *a = data();
  const float *b = other.data();
  const size_t dim = dimension();

  // Process in blocks of 4 for compiler auto-vectorization
  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
  size_t i = 0;
  const size_t block_end = dim - (dim % 4);
  for (; i < block_end; i += 4) {
    sum0 += a[i]     * b[i];
    sum1 += a[i + 1] * b[i + 1];
    sum2 += a[i + 2] * b[i + 2];
    sum3 += a[i + 3] * b[i + 3];
  }
  float result = sum0 + sum1 + sum2 + sum3;
  for (; i < dim; ++i) {
    result += a[i] * b[i];
  }
  return result;
}

float Vector::cosine_similarity(const Vector &other) const {
  if (dimension() != other.dimension()) {
    throw std::invalid_argument(
        "Vector dimensions must match for cosine similarity.");
  }

  const float *a = data();
  const float *b = other.data();
  const size_t dim = dimension();

  // Compute dot product, norm_a^2, and norm_b^2 in a single pass
  float dot_ab = 0.0f, norm_a_sq = 0.0f, norm_b_sq = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    dot_ab    += a[i] * b[i];
    norm_a_sq += a[i] * a[i];
    norm_b_sq += b[i] * b[i];
  }

  float denom = std::sqrt(norm_a_sq * norm_b_sq);
  if (denom < EPSILON)
    return 0.0f;
  return dot_ab / denom;
}

float Vector::euclidean_distance(const Vector &other) const {
  if (dimension() != other.dimension()) {
    throw std::invalid_argument(
        "Vector dimensions must match for Euclidean distance.");
  }

  float sum = 0.0f;
  const float *a = data();
  const float *b = other.data();
  const size_t dim = dimension();

  for (size_t i = 0; i < dim; ++i) {
    float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return std::sqrt(sum);
}

void Vector::normalize() {
  float norm_sq = 0.0f;
  for (const float &val : data_) {
    norm_sq += val * val;
  }
  if (norm_sq < EPSILON)
    return;
  float inv_norm = 1.0f / std::sqrt(norm_sq);
  for (float &val : data_) {
    val *= inv_norm;
  }
}

void Vector::serialize(std::ostream &out) const {
  uint32_t id_len = static_cast<uint32_t>(id_.length());
  out.write(reinterpret_cast<const char *>(&id_len), sizeof(id_len));
  out.write(id_.c_str(), id_len);

  uint32_t dim = static_cast<uint32_t>(dimension());
  out.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
  out.write(reinterpret_cast<const char *>(data_.data()), dim * sizeof(float));
}

Vector Vector::deserialize(std::istream &in) {
  uint32_t id_len;
  in.read(reinterpret_cast<char *>(&id_len), sizeof(id_len));
  std::string id(id_len, ' ');
  in.read(&id[0], id_len);

  uint32_t dim;
  in.read(reinterpret_cast<char *>(&dim), sizeof(dim));
  std::vector<float> data(dim);
  in.read(reinterpret_cast<char *>(data.data()), dim * sizeof(float));

  return Vector(std::move(data), std::move(id));
}

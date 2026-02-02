#pragma once

#include "../vector.hpp"
#include <memory>
#include <string>
#include <vector>

struct SearchResult {
  std::string id;
  float score;
  size_t index;

  bool operator>(const SearchResult &other) const {
    return score > other.score;
  }
};

class BaseIndex {
public:
  virtual ~BaseIndex() = default;

  virtual void add(const Vector &vec) = 0;
  virtual void remove(const std::string &id) = 0;
  virtual std::vector<SearchResult> search(const Vector &query, size_t k,
                                           float threshold = 0.0f) const = 0;

  virtual void add_batch(const std::vector<Vector> &vectors) {
    for (const auto &vec : vectors) {
      add(vec);
    }
  }

  virtual void build() = 0;
  virtual void clear() = 0;
  virtual size_t size() const = 0;

  virtual void save(const std::string &path) const = 0;
  virtual void load(const std::string &path) = 0;
};

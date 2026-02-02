#pragma once

#include "base_index.hpp"
#include <queue>
#include <unordered_map>

class BruteForceIndex : public BaseIndex {
private:
  std::vector<Vector> vectors_;
  std::unordered_map<std::string, size_t> id_to_index_;

public:
  void add(const Vector &vec) override;
  void remove(const std::string &id) override;
  std::vector<SearchResult> search(const Vector &query, size_t k,
                                   float threshold) const override;

  void build() override {} // Nothing to build for brute force
  void clear() override;
  size_t size() const override { return vectors_.size(); }

  void save(const std::string &path) const override;
  void load(const std::string &path) override;
};

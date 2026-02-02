#pragma once

#include "base_index.hpp"
#include <memory>
#include <queue>
#include <unordered_map>

class KDTreeIndex : public BaseIndex {
private:
  struct Node {
    size_t vector_idx;
    int split_dim;
    std::unique_ptr<Node> left;
    std::unique_ptr<Node> right;

    Node(size_t idx) : vector_idx(idx), split_dim(-1) {}
  };

  std::unique_ptr<Node> root_;
  std::vector<Vector> vectors_;
  std::unordered_map<std::string, size_t> id_to_index_;

  std::unique_ptr<Node> build_recursive(std::vector<size_t> &indices,
                                        int depth);
  void
  search_recursive(const Node *node, const Vector &query, size_t k,
                   float threshold,
                   std::priority_queue<SearchResult, std::vector<SearchResult>,
                                       std::greater<SearchResult>> &pq) const;

public:
  void add(const Vector &vec) override;
  void remove(const std::string &id) override;
  std::vector<SearchResult> search(const Vector &query, size_t k,
                                   float threshold) const override;

  void build() override;
  void clear() override;
  size_t size() const override { return vectors_.size(); }

  void save(const std::string &path) const override;
  void load(const std::string &path) override;
};

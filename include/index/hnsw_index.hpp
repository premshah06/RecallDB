#pragma once

#include "base_index.hpp"
#include <mutex>
#include <queue>
#include <random>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

class HNSWIndex : public BaseIndex {
private:
  struct Node {
    size_t vector_idx;
    std::vector<std::vector<size_t>> connections; // Connections per level

    Node(size_t idx) : vector_idx(idx) {}
  };

  size_t M_;               // Max connections per node
  size_t ef_construction_; // Build-time beam width
  size_t ef_search_;       // Search-time beam width
  double mult_;            // Level generation multiplier

  std::vector<Node> nodes_;
  std::vector<Vector> vectors_;
  std::unordered_map<std::string, size_t> id_to_index_;
  int entry_point_ = -1;
  int max_level_ = -1;

  mutable std::shared_mutex mutex_;
  std::mt19937 rng_;

  int get_random_level();
  std::priority_queue<SearchResult, std::vector<SearchResult>,
                      std::greater<SearchResult>>
  search_layer(const Vector &query, size_t entry, size_t ef, int level) const;

  void add_internal(const Vector &vec);
  void add_unlocked(const Vector &vec);
  void rebuild_unlocked();
  void clear_unlocked();
  void trim_connections(size_t node_idx, int level, size_t max_conn);

public:
  HNSWIndex(size_t M = 16, size_t ef_construction = 200);

  void add(const Vector &vec) override;
  void remove(const std::string &id) override;
  std::vector<SearchResult> search(const Vector &query, size_t k,
                                   float threshold) const override;

  void build() override;
  void clear() override;
  size_t size() const override { return vectors_.size(); }

  void set_ef_search(size_t ef) { ef_search_ = ef; }

  void save(const std::string &path) const override;
  void load(const std::string &path) override;
};

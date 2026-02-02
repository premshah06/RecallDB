#pragma once

#include "index/base_index.hpp"
#include "index/brute_force_index.hpp"
#include "index/hnsw_index.hpp"
#include "index/kdtree_index.hpp"
#include "memory_entry.hpp"
#include <memory>
#include <optional>
#include <shared_mutex>
#include <unordered_map>

enum class IndexType { BRUTE_FORCE, KDTREE, HNSW };

struct MemorySearchResult {
  std::string id;
  std::string content;
  float score;
  std::unordered_map<std::string, std::string> metadata;
};

struct MemoryStoreStats {
  size_t total_entries;
  size_t dimension;
  IndexType index_type;
  double avg_search_time_ms;
  size_t memory_usage_bytes;
};

class MemoryStore {
private:
  std::unique_ptr<BaseIndex> index_;
  std::unordered_map<std::string, MemoryEntry> entries_;
  size_t dimension_;
  IndexType index_type_;
  mutable std::shared_mutex mutex_;

public:
  MemoryStore(size_t dimension, IndexType type = IndexType::HNSW);

  std::string
  add(const std::vector<float> &embedding, const std::string &content,
      const std::unordered_map<std::string, std::string> &metadata = {});

  std::vector<MemorySearchResult>
  search(const std::vector<float> &query_embedding, size_t k = 10,
         float threshold = 0.0f,
         const std::unordered_map<std::string, std::string> &filter = {});

  bool remove(const std::string &id);
  std::optional<MemoryEntry> get(const std::string &id);

  void save(const std::string &path);
  void load(const std::string &path);

  size_t size() const;
  void clear();
  void rebuild_index();

  MemoryStoreStats get_stats() const;
};

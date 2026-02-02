#include "memory_store.hpp"
#include "utils/uuid.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>

// Simple ID generator
std::string generate_id() { return "mem_" + utils::generate_uuid(); }

MemoryStore::MemoryStore(size_t dimension, IndexType type)
    : dimension_(dimension), index_type_(type) {
  switch (type) {
  case IndexType::BRUTE_FORCE:
    index_ = std::make_unique<BruteForceIndex>();
    break;
  case IndexType::KDTREE:
    index_ = std::make_unique<KDTreeIndex>();
    break;
  case IndexType::HNSW:
    index_ = std::make_unique<HNSWIndex>();
    break;
  }
}

std::string
MemoryStore::add(const std::vector<float> &embedding,
                 const std::string &content,
                 const std::unordered_map<std::string, std::string> &metadata) {
  std::unique_lock lock(mutex_);

  if (embedding.size() != dimension_) {
    throw std::invalid_argument("Embedding dimension mismatch. Expected " +
        std::to_string(dimension_) + ", got " +
        std::to_string(embedding.size()) + ".");
  }

  std::string id = generate_id();
  MemoryEntry entry;
  entry.embedding = Vector(embedding, id);
  entry.content = content;
  entry.metadata = metadata;
  entry.created_at = std::chrono::system_clock::now();
  entry.accessed_at = entry.created_at;
  entry.access_count = 0;

  index_->add(entry.embedding);
  entries_.emplace(id, std::move(entry));

  return id;
}

std::vector<MemorySearchResult> MemoryStore::search(
    const std::vector<float> &query_embedding, size_t k, float threshold,
    const std::unordered_map<std::string, std::string> &filter) {
  std::shared_lock lock(mutex_);

  Vector query(query_embedding, "query");
  // Over-fetch to allow for metadata filtering
  size_t fetch_k = filter.empty() ? k : k * 3;
  auto raw_results = index_->search(query, fetch_k, threshold);

  std::vector<MemorySearchResult> results;
  results.reserve(k);
  for (const auto &res : raw_results) {
    if (results.size() >= k)
      break;

    auto it = entries_.find(res.id);
    if (it == entries_.end())
      continue;
    const auto &entry = it->second;

    // Apply metadata filters
    bool match = true;
    for (const auto &[fkey, fval] : filter) {
      auto meta_it = entry.metadata.find(fkey);
      if (meta_it == entry.metadata.end() || meta_it->second != fval) {
        match = false;
        break;
      }
    }

    if (match) {
      results.push_back({res.id, entry.content, res.score, entry.metadata});
    }
  }

  return results;
}

bool MemoryStore::remove(const std::string &id) {
  std::unique_lock lock(mutex_);
  auto it = entries_.find(id);
  if (it != entries_.end()) {
    index_->remove(id);
    entries_.erase(it);
    return true;
  }
  return false;
}

std::optional<MemoryEntry> MemoryStore::get(const std::string &id) {
  std::shared_lock lock(mutex_);
  auto it = entries_.find(id);
  if (it != entries_.end())
    return it->second;
  return std::nullopt;
}

void MemoryStore::save(const std::string &path) {
  std::shared_lock lock(mutex_);
  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot open file for writing: " + path);
  }

  // Header
  const char *magic = "AMS1";
  out.write(magic, 4);
  uint32_t dim = static_cast<uint32_t>(dimension_);
  out.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
  uint64_t count = entries_.size();
  out.write(reinterpret_cast<const char *>(&count), sizeof(count));

  for (const auto &[id, entry] : entries_) {
    entry.serialize(out);
  }
}

void MemoryStore::load(const std::string &path) {
  std::unique_lock lock(mutex_);
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("Cannot open file: " + path);
  }

  char magic[4];
  in.read(magic, 4);
  if (std::string(magic, 4) != "AMS1")
    throw std::runtime_error("Invalid file format");

  uint32_t dim;
  in.read(reinterpret_cast<char *>(&dim), sizeof(dim));
  dimension_ = dim;

  uint64_t count;
  in.read(reinterpret_cast<char *>(&count), sizeof(count));

  // Clear without re-acquiring the lock
  entries_.clear();
  index_->clear();

  for (uint64_t i = 0; i < count; ++i) {
    MemoryEntry entry = MemoryEntry::deserialize(in);
    std::string id = entry.embedding.id();
    index_->add(entry.embedding);
    entries_.emplace(std::move(id), std::move(entry));
  }
}

size_t MemoryStore::size() const {
  std::shared_lock lock(mutex_);
  return entries_.size();
}

void MemoryStore::clear() {
  std::unique_lock lock(mutex_);
  entries_.clear();
  index_->clear();
}

void MemoryStore::rebuild_index() {
  std::unique_lock lock(mutex_);
  index_->build();
}

MemoryStoreStats MemoryStore::get_stats() const {
  std::shared_lock lock(mutex_);
  MemoryStoreStats stats;
  stats.total_entries = entries_.size();
  stats.dimension = dimension_;
  stats.index_type = index_type_;
  stats.avg_search_time_ms = 0.0; // Placeholder
  stats.memory_usage_bytes =
      entries_.size() * (dimension_ * sizeof(float) + 100); // Rough estimate
  return stats;
}

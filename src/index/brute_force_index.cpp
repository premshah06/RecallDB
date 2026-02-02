#include "brute_force_index.hpp"
#include <algorithm>
#include <fstream>

void BruteForceIndex::add(const Vector &vec) {
  id_to_index_[vec.id()] = vectors_.size();
  vectors_.push_back(vec);
}

void BruteForceIndex::remove(const std::string &id) {
  auto it = id_to_index_.find(id);
  if (it != id_to_index_.end()) {
    size_t idx = it->second;
    // Swap with last element for O(1) removal
    if (vectors_.size() > 1 && idx < vectors_.size() - 1) {
      vectors_[idx] = std::move(vectors_.back());
      id_to_index_[vectors_[idx].id()] = idx;
    }
    vectors_.pop_back();
    id_to_index_.erase(it);
  }
}

std::vector<SearchResult> BruteForceIndex::search(const Vector &query, size_t k,
                                                  float threshold) const {
  std::priority_queue<SearchResult, std::vector<SearchResult>,
                      std::greater<SearchResult>>
      pq;

  for (size_t i = 0; i < vectors_.size(); ++i) {
    float score = query.cosine_similarity(vectors_[i]);
    if (score >= threshold) {
      pq.push({vectors_[i].id(), score, i});
      if (pq.size() > k) {
        pq.pop();
      }
    }
  }

  std::vector<SearchResult> results;
  while (!pq.empty()) {
    results.push_back(pq.top());
    pq.pop();
  }
  std::reverse(results.begin(), results.end());
  return results;
}

void BruteForceIndex::clear() {
  vectors_.clear();
  id_to_index_.clear();
}

void BruteForceIndex::save(const std::string &path) const {
  std::ofstream out(path, std::ios::binary);
  uint64_t count = vectors_.size();
  out.write(reinterpret_cast<const char *>(&count), sizeof(count));
  for (const auto &vec : vectors_) {
    vec.serialize(out);
  }
}

void BruteForceIndex::load(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  clear();
  uint64_t count;
  in.read(reinterpret_cast<char *>(&count), sizeof(count));
  vectors_.reserve(count);
  for (uint64_t i = 0; i < count; ++i) {
    add(Vector::deserialize(in));
  }
}

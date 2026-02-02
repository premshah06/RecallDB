#include "hnsw_index.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>

HNSWIndex::HNSWIndex(size_t M, size_t ef_construction)
    : M_(M), ef_construction_(ef_construction), ef_search_(50),
      rng_(std::random_device{}()) {
  mult_ = 1.0 / std::log(1.0 * M_);
}

int HNSWIndex::get_random_level() {
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double r = -std::log(dist(rng_)) * mult_;
  return static_cast<int>(r);
}

std::priority_queue<SearchResult, std::vector<SearchResult>,
                    std::greater<SearchResult>>
HNSWIndex::search_layer(const Vector &query, size_t entry, size_t ef,
                        int level) const {
  std::priority_queue<SearchResult, std::vector<SearchResult>,
                      std::greater<SearchResult>>
      top_candidates;
  std::priority_queue<SearchResult> candidates;
  std::set<size_t> visited;

  float d = query.cosine_similarity(vectors_[nodes_[entry].vector_idx]);
  top_candidates.push({vectors_[nodes_[entry].vector_idx].id(), d, entry});
  candidates.push({vectors_[nodes_[entry].vector_idx].id(), d, entry});
  visited.insert(entry);

  while (!candidates.empty()) {
    SearchResult current = candidates.top();
    candidates.pop();

    SearchResult worst = top_candidates.top();
    if (current.score < worst.score && top_candidates.size() >= ef)
      break;

    for (size_t neighbor : nodes_[current.index].connections[level]) {
      if (visited.find(neighbor) == visited.end()) {
        visited.insert(neighbor);
        float dist =
            query.cosine_similarity(vectors_[nodes_[neighbor].vector_idx]);

        if (top_candidates.size() < ef || dist > top_candidates.top().score) {
          candidates.push(
              {vectors_[nodes_[neighbor].vector_idx].id(), dist, neighbor});
          top_candidates.push(
              {vectors_[nodes_[neighbor].vector_idx].id(), dist, neighbor});
          if (top_candidates.size() > ef)
            top_candidates.pop();
        }
      }
    }
  }
  return top_candidates;
}

void HNSWIndex::add(const Vector &vec) {
  add_internal(vec);
}

void HNSWIndex::add_internal(const Vector &vec) {
  std::unique_lock lock(mutex_);
  add_unlocked(vec);
}

void HNSWIndex::add_unlocked(const Vector &vec) {
  size_t node_idx = nodes_.size();
  id_to_index_[vec.id()] = vectors_.size();
  vectors_.push_back(vec);
  nodes_.emplace_back(node_idx);

  int level = get_random_level();
  nodes_[node_idx].connections.resize(level + 1);

  if (entry_point_ == -1) {
    entry_point_ = static_cast<int>(node_idx);
    max_level_ = level;
    return;
  }

  int curr_entry = entry_point_;
  for (int l = max_level_; l > level; --l) {
    auto results = search_layer(vec, curr_entry, 1, l);
    curr_entry = static_cast<int>(results.top().index);
  }

  for (int l = std::min(level, max_level_); l >= 0; --l) {
    auto results = search_layer(vec, curr_entry, ef_construction_, l);
    std::vector<SearchResult> neighbors;
    while (!results.empty()) {
      neighbors.push_back(results.top());
      results.pop();
    }

    size_t max_conn = (l == 0) ? M_ * 2 : M_;
    for (auto &n : neighbors) {
      if (nodes_[node_idx].connections[l].size() < max_conn) {
        nodes_[node_idx].connections[l].push_back(n.index);
      }
      nodes_[n.index].connections[l].push_back(node_idx);

      // Trim connections: remove the least similar neighbor
      if (nodes_[n.index].connections[l].size() > max_conn) {
        trim_connections(n.index, l, max_conn);
      }
    }
    if (!neighbors.empty())
      curr_entry = static_cast<int>(neighbors.back().index);
  }

  if (level > max_level_) {
    max_level_ = level;
    entry_point_ = static_cast<int>(node_idx);
  }
}

void HNSWIndex::remove(const std::string &id) {
  std::unique_lock lock(mutex_);
  auto it = id_to_index_.find(id);
  if (it != id_to_index_.end()) {
    size_t idx = it->second;
    // Swap with last for O(1) removal from vector, then rebuild graph
    if (vectors_.size() > 1 && idx < vectors_.size() - 1) {
      vectors_[idx] = std::move(vectors_.back());
      id_to_index_[vectors_[idx].id()] = idx;
    }
    vectors_.pop_back();
    id_to_index_.erase(it);
    // Rebuild the graph structure (lock already held, use unlocked variant)
    rebuild_unlocked();
  }
}

std::vector<SearchResult> HNSWIndex::search(const Vector &query, size_t k,
                                            float threshold) const {
  std::shared_lock lock(mutex_);
  if (entry_point_ == -1)
    return {};

  size_t curr_entry = entry_point_;
  for (int l = max_level_; l > 0; --l) {
    auto results = search_layer(query, curr_entry, 1, l);
    curr_entry = results.top().index;
  }

  auto final_results = search_layer(query, curr_entry, ef_search_, 0);

  std::vector<SearchResult> results;
  while (!final_results.empty()) {
    SearchResult r = final_results.top();
    final_results.pop();
    if (r.score >= threshold) {
      results.push_back(
          {vectors_[nodes_[r.index].vector_idx].id(), r.score, r.index});
    }
  }
  std::reverse(results.begin(), results.end());
  if (results.size() > k)
    results.resize(k);
  return results;
}

void HNSWIndex::build() {
  std::unique_lock lock(mutex_);
  rebuild_unlocked();
}

void HNSWIndex::rebuild_unlocked() {
  auto temp_vectors = std::move(vectors_);
  clear_unlocked();
  for (auto &v : temp_vectors) {
    add_unlocked(v);
  }
}

void HNSWIndex::trim_connections(size_t node_idx, int level, size_t max_conn) {
  auto &conns = nodes_[node_idx].connections[level];
  const Vector &base = vectors_[nodes_[node_idx].vector_idx];

  // Find the weakest connection and remove it
  float worst_score = std::numeric_limits<float>::max();
  size_t worst_idx = 0;
  for (size_t i = 0; i < conns.size(); ++i) {
    float score = base.cosine_similarity(vectors_[nodes_[conns[i]].vector_idx]);
    if (score < worst_score) {
      worst_score = score;
      worst_idx = i;
    }
  }
  conns.erase(conns.begin() + worst_idx);
}

void HNSWIndex::clear() {
  std::unique_lock lock(mutex_);
  clear_unlocked();
}

void HNSWIndex::clear_unlocked() {
  nodes_.clear();
  vectors_.clear();
  id_to_index_.clear();
  entry_point_ = -1;
  max_level_ = -1;
}

void HNSWIndex::save(const std::string &path) const {
  std::ofstream out(path, std::ios::binary);
  uint64_t count = vectors_.size();
  out.write(reinterpret_cast<const char *>(&count), sizeof(count));
  for (const auto &vec : vectors_) {
    vec.serialize(out);
  }
}

void HNSWIndex::load(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  clear();
  uint64_t count;
  in.read(reinterpret_cast<char *>(&count), sizeof(count));
  for (uint64_t i = 0; i < count; ++i) {
    add(Vector::deserialize(in));
  }
}

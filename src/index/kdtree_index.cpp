#include "kdtree_index.hpp"
#include <algorithm>
#include <fstream>

void KDTreeIndex::add(const Vector &vec) {
  id_to_index_[vec.id()] = vectors_.size();
  vectors_.push_back(vec);
  // Note: Rebuilding is usually required for balance, but we can do it lazily
}

void KDTreeIndex::remove(const std::string &id) {
  auto it = id_to_index_.find(id);
  if (it != id_to_index_.end()) {
    size_t idx = it->second;
    if (vectors_.size() > 1 && idx < vectors_.size() - 1) {
      vectors_[idx] = std::move(vectors_.back());
      id_to_index_[vectors_[idx].id()] = idx;
    }
    vectors_.pop_back();
    id_to_index_.erase(it);
    build(); // Rebuild tree structure after removal
  }
}

void KDTreeIndex::build() {
  if (vectors_.empty()) {
    root_ = nullptr;
    return;
  }
  std::vector<size_t> indices(vectors_.size());
  std::iota(indices.begin(), indices.end(), 0);
  root_ = build_recursive(indices, 0);
}

std::unique_ptr<KDTreeIndex::Node>
KDTreeIndex::build_recursive(std::vector<size_t> &indices, int depth) {
  if (indices.empty())
    return nullptr;

  size_t dim = vectors_[0].dimension();
  int split_dim = depth % dim;

  std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
    return vectors_[a].data()[split_dim] < vectors_[b].data()[split_dim];
  });

  size_t mid = indices.size() / 2;
  auto node = std::make_unique<Node>(indices[mid]);
  node->split_dim = split_dim;

  std::vector<size_t> left_indices(indices.begin(), indices.begin() + mid);
  std::vector<size_t> right_indices(indices.begin() + mid + 1, indices.end());

  node->left = build_recursive(left_indices, depth + 1);
  node->right = build_recursive(right_indices, depth + 1);

  return node;
}

std::vector<SearchResult> KDTreeIndex::search(const Vector &query, size_t k,
                                              float threshold) const {
  std::priority_queue<SearchResult, std::vector<SearchResult>,
                      std::greater<SearchResult>>
      pq;
  if (root_) {
    search_recursive(root_.get(), query, k, threshold, pq);
  }

  std::vector<SearchResult> results;
  while (!pq.empty()) {
    results.push_back(pq.top());
    pq.pop();
  }
  std::reverse(results.begin(), results.end());
  return results;
}

void KDTreeIndex::search_recursive(
    const Node *node, const Vector &query, size_t k, float threshold,
    std::priority_queue<SearchResult, std::vector<SearchResult>,
                        std::greater<SearchResult>> &pq) const {
  if (!node)
    return;

  const Vector &vec = vectors_[node->vector_idx];
  float score = query.cosine_similarity(vec);

  if (score >= threshold) {
    pq.push({vec.id(), score, node->vector_idx});
    if (pq.size() > k) {
      pq.pop();
    }
  }

  int split_dim = node->split_dim;
  float diff = query.data()[split_dim] - vec.data()[split_dim];

  Node *next = (diff < 0) ? node->left.get() : node->right.get();
  Node *other = (diff < 0) ? node->right.get() : node->left.get();

  // Always search the closer subtree
  search_recursive(next, query, k, threshold, pq);

  // Prune the other subtree: only visit if the splitting plane is close
  // enough that it could contain better results. Use L2 distance on the
  // split dimension as a lower-bound heuristic. If we don't have k results
  // yet, or the split-plane distance is small enough relative to our worst
  // current score, explore the other side.
  bool should_explore = pq.size() < k;
  if (!should_explore) {
    // Heuristic: if the absolute difference on the split dimension is
    // small relative to the vector magnitude, the other side may have
    // good cosine-similarity matches. This uses a distance-based bound.
    float split_dist_sq = diff * diff;
    float worst_score = pq.top().score;
    // Convert cosine threshold to a distance bound: lower cosine = farther
    // When worst_score is low, we need to explore more broadly
    should_explore = (split_dist_sq < (1.0f - worst_score + 0.1f));
  }

  if (should_explore) {
    search_recursive(other, query, k, threshold, pq);
  }
}

void KDTreeIndex::clear() {
  root_ = nullptr;
  vectors_.clear();
  id_to_index_.clear();
}

void KDTreeIndex::save(const std::string &path) const {
  std::ofstream out(path, std::ios::binary);
  uint64_t count = vectors_.size();
  out.write(reinterpret_cast<const char *>(&count), sizeof(count));
  for (const auto &vec : vectors_) {
    vec.serialize(out);
  }
}

void KDTreeIndex::load(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  clear();
  uint64_t count;
  in.read(reinterpret_cast<char *>(&count), sizeof(count));
  vectors_.reserve(count);
  for (uint64_t i = 0; i < count; ++i) {
    add(Vector::deserialize(in));
  }
  build();
}

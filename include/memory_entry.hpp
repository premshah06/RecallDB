#pragma once

#include "vector.hpp"
#include <chrono>
#include <string>
#include <unordered_map>

struct MemoryEntry {
  Vector embedding;
  std::string content;
  std::unordered_map<std::string, std::string> metadata;
  std::chrono::system_clock::time_point created_at;
  std::chrono::system_clock::time_point accessed_at;
  uint32_t access_count;

  MemoryEntry() : access_count(0) {}

  // Serialization
  void serialize(std::ostream &out) const;
  static MemoryEntry deserialize(std::istream &in);
};

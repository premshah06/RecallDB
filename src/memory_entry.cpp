#include "memory_entry.hpp"
#include <iostream>
#include <ostream>

void MemoryEntry::serialize(std::ostream &out) const {
  embedding.serialize(out); 

  uint32_t content_len = static_cast<uint32_t>(content.length());
  out.write(reinterpret_cast<const char *>(&content_len), sizeof(content_len));
  out.write(content.c_str(), content_len);

  uint32_t meta_count = static_cast<uint32_t>(metadata.size());
  out.write(reinterpret_cast<const char *>(&meta_count), sizeof(meta_count));
  for (const auto &[key, value] : metadata) {
    uint32_t k_len = static_cast<uint32_t>(key.length());
    out.write(reinterpret_cast<const char *>(&k_len), sizeof(k_len));
    out.write(key.c_str(), k_len);

    uint32_t v_len = static_cast<uint32_t>(value.length());
    out.write(reinterpret_cast<const char *>(&v_len), sizeof(v_len));
    out.write(value.c_str(), v_len);
  }

  auto created_t = std::chrono::system_clock::to_time_t(created_at);
  auto accessed_t = std::chrono::system_clock::to_time_t(accessed_at);
  out.write(reinterpret_cast<const char *>(&created_t), sizeof(created_t));
  out.write(reinterpret_cast<const char *>(&accessed_t), sizeof(accessed_t));
  out.write(reinterpret_cast<const char *>(&access_count),
            sizeof(access_count));
}

MemoryEntry MemoryEntry::deserialize(std::istream &in) {
  MemoryEntry entry;
  entry.embedding = Vector::deserialize(in);

  uint32_t content_len;
  in.read(reinterpret_cast<char *>(&content_len), sizeof(content_len));
  entry.content.resize(content_len);
  in.read(&entry.content[0], content_len);

  uint32_t meta_count;
  in.read(reinterpret_cast<char *>(&meta_count), sizeof(meta_count));
  for (uint32_t i = 0; i < meta_count; ++i) {
    uint32_t k_len, v_len;
    in.read(reinterpret_cast<char *>(&k_len), sizeof(k_len));
    std::string key(k_len, ' ');
    in.read(&key[0], k_len);

    in.read(reinterpret_cast<char *>(&v_len), sizeof(v_len));
    std::string value(v_len, ' ');
    in.read(&value[0], v_len);
    entry.metadata[key] = value;
  }

  std::time_t created_t, accessed_t;
  in.read(reinterpret_cast<char *>(&created_t), sizeof(created_t));
  in.read(reinterpret_cast<char *>(&accessed_t), sizeof(accessed_t));
  entry.created_at = std::chrono::system_clock::from_time_t(created_t);
  entry.accessed_at = std::chrono::system_clock::from_time_t(accessed_t);

  in.read(reinterpret_cast<char *>(&entry.access_count),
          sizeof(entry.access_count));

  return entry;
}

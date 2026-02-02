#include "uuid.hpp"
#include <mutex>
#include <random>

namespace utils {
std::string generate_uuid() {
  static std::mutex mtx;
  static std::mt19937 gen(std::random_device{}());
  static std::uniform_int_distribution<> dis(0, 15);
  static constexpr char hex_chars[] = "0123456789abcdef";

  std::lock_guard<std::mutex> lock(mtx);

  // Pre-allocate exact UUID size: 8-4-4-4-12 = 32 hex + 4 dashes = 36
  char buf[37];
  int pos = 0;

  for (int i = 0; i < 8; ++i)
    buf[pos++] = hex_chars[dis(gen)];
  buf[pos++] = '-';
  for (int i = 0; i < 4; ++i)
    buf[pos++] = hex_chars[dis(gen)];
  buf[pos++] = '-';
  buf[pos++] = '4'; // UUID v4
  for (int i = 0; i < 3; ++i)
    buf[pos++] = hex_chars[dis(gen)];
  buf[pos++] = '-';
  buf[pos++] = hex_chars[8 + (dis(gen) & 0x3)]; // variant: 8, 9, a, b
  for (int i = 0; i < 3; ++i)
    buf[pos++] = hex_chars[dis(gen)];
  buf[pos++] = '-';
  for (int i = 0; i < 12; ++i)
    buf[pos++] = hex_chars[dis(gen)];
  buf[pos] = '\0';

  return std::string(buf, 36);
}
} // namespace utils

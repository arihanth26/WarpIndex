// SPDX-License-Identifier: MIT
//
// Minimal little-endian binary I/O for index persistence (internal).
// Every read is bounds- and stream-checked; a short or corrupt file throws
// InvalidArgument instead of producing a partial index.
#pragma once

#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

#include "warpindex/error.hpp"

namespace warpindex::detail {

class Writer {
 public:
  explicit Writer(std::ostream& out) : out_(out) {}
  template <typename T>
  void pod(const T& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    out_.write(reinterpret_cast<const char*>(&v), sizeof(T));
    check();
  }
  void str(const std::string& s) {
    pod<std::uint64_t>(s.size());
    out_.write(s.data(), static_cast<std::streamsize>(s.size()));
    check();
  }
  template <typename T>
  void vec(const std::vector<T>& v) {
    static_assert(std::is_trivially_copyable_v<T>);
    pod<std::uint64_t>(v.size());
    if (!v.empty())
      out_.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    check();
  }

 private:
  void check() {
    if (!out_) throw Error("index save: write failed");
  }
  std::ostream& out_;
};

class Reader {
 public:
  explicit Reader(std::istream& in) : in_(in) {}
  template <typename T>
  T pod() {
    static_assert(std::is_trivially_copyable_v<T>);
    T v{};
    in_.read(reinterpret_cast<char*>(&v), sizeof(T));
    check();
    return v;
  }
  std::string str(std::size_t max_len = 1u << 20) {
    const auto n = pod<std::uint64_t>();
    if (n > max_len) throw InvalidArgument("index load: corrupt string length");
    std::string s(n, '\0');
    in_.read(s.data(), static_cast<std::streamsize>(n));
    check();
    return s;
  }
  template <typename T>
  std::vector<T> vec(std::uint64_t max_elems = std::numeric_limits<std::uint64_t>::max() / 16) {
    const auto n = pod<std::uint64_t>();
    if (n > max_elems) throw InvalidArgument("index load: corrupt array length");
    std::vector<T> v(n);
    if (n) in_.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    check();
    return v;
  }

 private:
  void check() {
    if (!in_) throw InvalidArgument("index load: file is truncated or unreadable");
  }
  std::istream& in_;
};

}  // namespace warpindex::detail

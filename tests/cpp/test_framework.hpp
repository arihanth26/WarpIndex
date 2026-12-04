// SPDX-License-Identifier: MIT
//
// Minimal self-contained test harness. WarpIndex avoids a mandatory GoogleTest
// dependency so the CPU test suite builds anywhere a C++17 compiler exists
// (including offline machines and cluster login nodes).
//
// Usage:
//   WI_TEST(my_case) { WI_CHECK(1 + 1 == 2); }
//   int main(int argc, char** argv) { return wi::run_all(argc, argv); }
//
// A test may call WI_SKIP("reason"); if every executed test skipped, the
// binary exits with code 77, which CTest maps to "Skipped" via the
// SKIP_RETURN_CODE property.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace wi {

struct TestCase {
  const char* name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> r;
  return r;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Skip : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline std::string where(const char* file, int line) {
  std::ostringstream os;
  os << file << ":" << line;
  return os.str();
}

inline int run_all(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : nullptr;
  int passed = 0, failed = 0, skipped = 0;
  for (const auto& t : registry()) {
    if (filter && std::strstr(t.name, filter) == nullptr) continue;
    try {
      t.fn();
      ++passed;
      std::printf("[ PASS ] %s\n", t.name);
    } catch (const Skip& s) {
      ++skipped;
      std::printf("[ SKIP ] %s: %s\n", t.name, s.what());
    } catch (const Failure& f) {
      ++failed;
      std::printf("[ FAIL ] %s\n         %s\n", t.name, f.what());
    } catch (const std::exception& e) {
      ++failed;
      std::printf("[ FAIL ] %s\n         unexpected exception: %s\n", t.name, e.what());
    }
  }
  std::printf("\n%d passed, %d failed, %d skipped\n", passed, failed, skipped);
  if (failed > 0) return 1;
  if (passed == 0 && skipped > 0) return 77;
  return 0;
}

}  // namespace wi

#define WI_CONCAT_(a, b) a##b
#define WI_CONCAT(a, b) WI_CONCAT_(a, b)

#define WI_TEST(name)                                                                 \
  static void WI_CONCAT(wi_test_, name)();                                            \
  static ::wi::Registrar WI_CONCAT(wi_reg_, name)(#name, &WI_CONCAT(wi_test_, name)); \
  static void WI_CONCAT(wi_test_, name)()

#define WI_FAIL(msg)                                          \
  do {                                                        \
    std::ostringstream wi_os_;                                \
    wi_os_ << ::wi::where(__FILE__, __LINE__) << ": " << msg; \
    throw ::wi::Failure(wi_os_.str());                        \
  } while (0)

#define WI_SKIP(msg) throw ::wi::Skip(msg)

#define WI_CHECK(cond)                            \
  do {                                            \
    if (!(cond)) WI_FAIL("check failed: " #cond); \
  } while (0)

#define WI_CHECK_EQ(a, b)                                                                 \
  do {                                                                                    \
    const auto wi_a_ = (a);                                                               \
    const auto wi_b_ = (b);                                                               \
    if (!(wi_a_ == wi_b_)) WI_FAIL(#a " == " #b " failed: " << wi_a_ << " vs " << wi_b_); \
  } while (0)

// |a - b| <= abs_tol + rel_tol * |b|
#define WI_CHECK_NEAR(a, b, abs_tol, rel_tol)                                                      \
  do {                                                                                             \
    const double wi_a_ = static_cast<double>(a);                                                   \
    const double wi_b_ = static_cast<double>(b);                                                   \
    const double wi_tol_ = (abs_tol) + (rel_tol) * std::fabs(wi_b_);                               \
    if (!(std::fabs(wi_a_ - wi_b_) <= wi_tol_))                                                    \
      WI_FAIL(#a " ~= " #b " failed: " << wi_a_ << " vs " << wi_b_ << " (tol " << wi_tol_ << ")"); \
  } while (0)

#define WI_CHECK_THROWS_AS(expr, ExType)                                  \
  do {                                                                    \
    bool wi_caught_ = false;                                              \
    try {                                                                 \
      (void)(expr);                                                       \
    } catch (const ExType&) {                                             \
      wi_caught_ = true;                                                  \
    } catch (const std::exception& wi_e_) {                               \
      WI_FAIL(#expr " threw the wrong exception type: " << wi_e_.what()); \
    }                                                                     \
    if (!wi_caught_) WI_FAIL(#expr " did not throw " #ExType);            \
  } while (0)

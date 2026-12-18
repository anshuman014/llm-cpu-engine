#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Each add needs the previous result, and an integer add takes one cycle, so
// this runs at one add per clock cycle: adds per second = clock speed.
__attribute__((noinline)) uint64_t IntAddChain(int64_t n) {
  uint64_t a = 0;
  for (int64_t i = 0; i < n; ++i) {
    asm volatile("add %0, %0, #1" : "+r"(a));
  }
  return a;
}

// The same with float adds, and with fused multiply-adds.
__attribute__((noinline)) float FaddChain(int64_t n, float x) {
  float a = 0;
  for (int64_t i = 0; i < n; ++i) {
    asm volatile("fadd %s0, %s0, %s1" : "+w"(a) : "w"(x));
  }
  return a;
}

__attribute__((noinline)) float FmaddChain(int64_t n, float x) {
  float a = 0;
  for (int64_t i = 0; i < n; ++i) {
    asm volatile("fmadd %s0, %s1, %s1, %s0" : "+w"(a) : "w"(x));
  }
  return a;
}

// Eight independent chains: nothing waits for anything else.
__attribute__((noinline)) float EightChains(int64_t n, float x) {
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  float a4 = 0, a5 = 0, a6 = 0, a7 = 0;

  for (int64_t i = 0; i < n; ++i) {
    a0 = a0 * 0.999999f + x;
    a1 = a1 * 0.999999f + x;
    a2 = a2 * 0.999999f + x;
    a3 = a3 * 0.999999f + x;
    a4 = a4 * 0.999999f + x;
    a5 = a5 * 0.999999f + x;
    a6 = a6 * 0.999999f + x;
    a7 = a7 * 0.999999f + x;
  }

  return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// Follow a random chain through `bytes` of memory.
// Each load needs the address produced by the previous load,
// so loads can't overlap.
double ChaseNs(size_t bytes) {
  const size_t stops = bytes / 128; // one stop per 128-byte cache line

  std::vector<size_t> order(stops);
  std::iota(order.begin(), order.end(), 0);

  std::shuffle(order.begin() + 1, order.end(), std::mt19937_64(42));

  std::vector<size_t> next(stops * 16);

  for (size_t i = 0; i < stops; ++i) {
    next[order[i] * 16] = order[(i + 1) % stops] * 16;
  }

  const int64_t steps = 20'000'000;
  size_t p = 0;

  const double start = Now();

  for (int64_t i = 0; i < steps; ++i) {
    p = next[p];
  }

  const double elapsed = Now() - start;

  if (p == 12345678) {
    std::printf(" "); // uses p, so the compiler can't delete the loop
  }

  return elapsed / steps * 1e9;
}

// Read a big array front to back, with four independent sums.
__attribute__((noinline)) uint64_t ReadAll(const std::vector<uint64_t> &data) {
  uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;

  for (size_t i = 0; i + 4 <= data.size(); i += 4) {
    s0 += data[i];
    s1 += data[i + 1];
    s2 += data[i + 2];
    s3 += data[i + 3];
  }

  return s0 + s1 + s2 + s3;
}

int main() {
  const int64_t n = 1'000'000'000;

  IntAddChain(n / 10); // warm-up: let the clock speed ramp up

  // Measure clock speed.
  double start = Now();

  volatile uint64_t r0 = IntAddChain(n);

  const double ghz = n / (Now() - start) / 1e9;

  std::printf("clock              : %.2f GHz\n", ghz);

  // Measure float addition latency.
  start = Now();

  volatile float r1 = FaddChain(n, 1e-9f);

  std::printf("float add chain    : %.2f cycles per add\n",
              ghz / (n / (Now() - start) / 1e9));

  // Measure fused multiply-add latency.
  start = Now();

  volatile float r2 = FmaddChain(n, 1e-9f);

  std::printf("multiply-add chain : %.2f cycles per multiply-add\n",
              ghz / (n / (Now() - start) / 1e9));

  // Measure independent arithmetic throughput.
  start = Now();

  volatile float r3 = EightChains(n / 8, 1e-7f);

  std::printf("8 independent      : %.2f GFLOP/s\n",
              2.0 * n / (Now() - start) / 1e9);

  // Measure memory latency at different working-set sizes.
  for (size_t kib : {16, 64, 128, 256, 1024, 4096, 12288, 32768, 131072}) {

    std::printf("one load, %6zu KiB of data: %6.2f ns\n", kib,
                ChaseNs(kib * 1024));
  }

  // Measure sequential memory bandwidth.
  std::vector<uint64_t> big(1ull << 27, 1);
  // 2^27 x 8 bytes = 1 GiB

  ReadAll(big); // first pass touches every page

  start = Now();

  volatile uint64_t r4 = ReadAll(big);

  std::printf("read 1 GiB         : %.1f GB/s\n",
              big.size() * 8.0 / (Now() - start) / 1e9);

  (void)r0;
  (void)r1;
  (void)r2;
  (void)r3;
  (void)r4;

  return 0;
}
// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_accum_rounding_isolated_negative.cpp -o test_accum_rounding_isolated_negative
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

#define K 2

static uint32_t f32_to_bits(float f){ uint32_t r; std::memcpy(&r,&f,sizeof(r)); return r; }
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(v)); return v; }
static float bf16_bits_to_f32(uint16_t bf16_bits){
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f; std::memcpy(&f,&raw,sizeof(f)); return f;
}

void run_case(const char* label, uint16_t a0_bits, uint16_t b0_bits, float c_init){
    std::cout << "================ " << label << " ================\n";

    // Inputs print
    std::cout << "A[0] : " << std::scientific << bf16_bits_to_f32(a0_bits) << "\n";
    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(a0_bits) << " : 0x" << std::hex << a0_bits << "\n";
    std::cout << "B[0] : " << std::scientific << bf16_bits_to_f32(b0_bits) << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(b0_bits) << " : 0x" << std::hex << b0_bits << "\n";
    std::cout << "C init (FP32) : " << std::scientific << c_init
              << " raw=" << std::bitset<32>(f32_to_bits(c_init)) << " : 0x" << std::hex << f32_to_bits(c_init) << std::dec << "\n";

    // Prepare lanes: one product only (lane 0), lane 1 zeros
    alignas(64) __bf16 a_lane[K], b_lane[K];
    std::memcpy(&a_lane[0], &a0_bits, sizeof(a0_bits));
    std::memcpy(&b_lane[0], &b0_bits, sizeof(b0_bits));
    uint16_t zero = 0x0000;
    std::memcpy(&a_lane[1], &zero, sizeof(zero));
    std::memcpy(&b_lane[1], &zero, sizeof(zero));

    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0,(uint64_t)K);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0,(uint64_t)1);

    svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lane);
    svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lane);

    svfloat32_t acc = svdup_f32(c_init);
    acc = svbfmmla_f32(acc, a_vec, b_vec); // acc += a0*b0

    float d;
    svst1(pg_f32, &d, acc);
    uint32_t d_bits = f32_to_bits(d);

    // Neighbors around -2.0
    float base = -2.0f;
    float up   = std::nextafterf(base, INFINITY);   // -2.0 + 1 ULP (less negative)
    float down = std::nextafterf(base, -INFINITY);  // -2.0 - 1 ULP (more negative)
    float ulp  = std::fabs(down - base);            // positive ULP magnitude

    uint32_t base_bits = f32_to_bits(base);
    uint32_t up_bits   = f32_to_bits(up);
    uint32_t down_bits = f32_to_bits(down);

    float delta = d - base;

    std::cout << "Result d=" << std::scientific << d
              << " raw=" << std::bitset<32>(d_bits) << " : 0x" << std::hex << d_bits << std::dec << "\n";
    std::cout << "delta=" << delta << " ulp=" << ulp << " delta/ULP=" << (delta/ulp) << "\n";

    if (d_bits == base_bits) {
        std::cout << "Result==> Rounding to base (-2.0)\n";
    } else if (d_bits == up_bits) {
        std::cout << "Result==> Rounding up/nearest (toward less negative)\n";
    } else if (d_bits == down_bits) {
        std::cout << "Result==> Rounding down (toward more negative)\n";
    } else {
        std::cout << "Result==> Non-canonical neighbor\n";
    }
    std::cout << "\n";
}

int main(){
    std::cout << std::scientific;

    // Case q: negative crumb ~ -(2^-23 + 2^-24), seed C=-2.0
    run_case("Case q (negative crumb)", 0x3F80, 0xB250, -2.0f);

    // Case A: negative crumb < 0.5 ULP
    run_case("Case A (neg crumb < 0.5 ULP)", 0x3F80, 0xB200, -2.0f);

    // Case B: negative crumb > 0.5 ULP
    run_case("Case B (neg crumb > 0.5 ULP)", 0x3F80, 0xB400, -2.0f);

    // Case C: tie-to-even, negative crumb ≈ 0.5 ULP
    run_case("Case C (neg tie-to-even)", 0x3F80, 0xB380, -2.0f);

    return 0;
}

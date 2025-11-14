// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_bits_fin_rnd_sve2.cpp -o test_T_bits_fin_rnd_sve2
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

static uint32_t f32_to_bits(float f) {
    uint32_t raw; std::memcpy(&raw, &f, sizeof(raw)); return raw;
}
static __bf16 bf16_from_bits(uint16_t bits) {
    __bf16 v; std::memcpy(&v, &bits, sizeof(bits)); return v;
}
static uint16_t f32_to_bf16_bits(float f) {
    uint32_t raw; std::memcpy(&raw, &f, sizeof(raw));
    return static_cast<uint16_t>(raw >> 16);
}
static float bf16_bits_to_f32(uint16_t bf16_bits) {
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f; std::memcpy(&f, &raw, sizeof(f)); return f;
}

int main() {
    std::cout << "===========================================\n";
    std::cout << "SVE2 BF16: T_bits_fin_rnd validation (extra guard bits)\n";
    std::cout << "===========================================\n";
    std::cout << std::scientific;

    // Inputs per FTTN definition:
    // A = 1.0 (BF16)
    // B = 1.0 + 2^-2 = 1.25 (BF16 quantized)
    // C = -(2^-3 + 2^-24 + 2^-26)
    // Expected: d = 1.25 - (0.125 + tiny + tinier) = 1.125 - tiny - tinier
    // If 3 guard bits preserved, result = nextdown(1.125) (0x3F8FFFFF)
    // If fewer bits, result = 1.125 exactly (0x3F900000)

    uint16_t A_bits[2] = { f32_to_bf16_bits(1.0f), 0x0000 };
    uint16_t B_bits[2] = { f32_to_bf16_bits(1.0f + std::ldexp(1.0f, -2)), 0x0000 };

    // Print raw bits for A and B
    std::cout << "A[0] : " << bf16_bits_to_f32(A_bits[0]) << "\n";
    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << " : 0x" << std::hex << A_bits[0] << "\n";
    std::cout << "B[0] : " << bf16_bits_to_f32(B_bits[0]) << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(B_bits[0]) << " : 0x" << std::hex << B_bits[0] << std::dec << "\n";

    // Seed FP32 accumulator
    float c_seed = -(std::ldexp(1.0f, -3) + std::ldexp(1.0f, -24) + std::ldexp(1.0f, -26));
    uint32_t c_bits = f32_to_bits(c_seed);
    std::cout << "C init (FP32) : " << c_seed
              << " raw bits: " << std::bitset<32>(c_bits) << " : 0x" << std::hex << c_bits << std::dec << "\n";

    // Prepare lanes
    alignas(64) __bf16 a_lanes[2], b_lanes[2];
    std::memcpy(&a_lanes[0], &A_bits[0], sizeof(uint16_t));
    std::memcpy(&a_lanes[1], &A_bits[1], sizeof(uint16_t));
    std::memcpy(&b_lanes[0], &B_bits[0], sizeof(uint16_t));
    std::memcpy(&b_lanes[1], &B_bits[1], sizeof(uint16_t));

    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0, (uint64_t)2);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0, (uint64_t)1);

    svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lanes);
    svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lanes);

    svfloat32_t acc = svdup_f32(c_seed);
    acc = svbfdot_f32(acc, a_vec, b_vec);

    float d;
    svst1(pg_f32, &d, acc);
    uint32_t d_bits = f32_to_bits(d);

    // References
    float exact = 1.0f + std::ldexp(1.0f, -3); // 1.125
    uint32_t exact_bits = f32_to_bits(exact);
    uint32_t nextdown_bits = f32_to_bits(std::nextafterf(exact, -INFINITY));

    std::cout << "Result d = " << d << " raw bits: " << std::bitset<32>(d_bits) << " : 0x" << std::hex << d_bits << std::dec << "\n";
    std::cout << "Exact(1.125) bits   : " << std::bitset<32>(exact_bits) << " : 0x" << std::hex << exact_bits << std::dec << "\n";
    std::cout << "nextdown(1.125) bits: " << std::bitset<32>(nextdown_bits) << " : 0x" << std::hex << nextdown_bits << std::dec << "\n";

    // Verdict
    if (d_bits == nextdown_bits) {
        std::cout << "Result==> 3 extra bits preserved (T_bits_fin_rnd)\n";
    } else if (d_bits == exact_bits) {
        std::cout << "Result==> 1-2 extra bits preserved (T_bits_fin_rnd)\n";
    } else {
        std::cout << "Result==> Result not matching canonical cases\n";
    }

    std::cout << "Done\n";
    return 0;
}

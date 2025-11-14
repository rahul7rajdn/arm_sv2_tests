// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T1bit_sve2.cpp -o test_T1bit_sve2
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
static float bf16_bits_to_f32(uint16_t bf16_bits) {
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f; std::memcpy(&f, &raw, sizeof(f)); return f;
}

int main() {
    std::cout << "=========================================\n";
    std::cout << "SVE2 BF16 T_1_bit validation (guard bit)\n";
    std::cout << "=========================================\n";
    std::cout << std::scientific;

    // BF16 encodings
    const uint16_t A_bits[2] = {0x3F80, 0x0000}; // [1.0, 0.0]
    const uint16_t B_bits[2] = {0x3F80, 0x0000}; // [1.0, 0.0]

    // Print raw bits for A and B
    std::cout << "A[0] : " << bf16_bits_to_f32(A_bits[0]) << "\n";
    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << " : 0x" << std::hex << A_bits[0] << "\n";
    std::cout << "B[0] : " << bf16_bits_to_f32(B_bits[0]) << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(B_bits[0]) << " : 0x" << std::hex << B_bits[0] << std::dec << "\n";

    // Compute half ULP at 1.0
    float ulp = std::nextafterf(1.0f, 2.0f) - 1.0f; // ULP at 1.0
    float half_ulp = 0.5f * ulp;                    // (2^-1 * ULP)

    // Seed accumulator with -(1.0 - half_ulp)
    float below_one = 1.0f - half_ulp;
    float c_init = -below_one;

    uint32_t c_bits = f32_to_bits(c_init);
    std::cout << "ULP(1.0) = " << ulp << "\n";
    std::cout << "Half ULP = " << half_ulp << "\n";
    std::cout << "Seed C[0] = " << c_init << " raw bits: " << std::bitset<32>(c_bits) << " : 0x" << std::hex << c_bits << std::dec << "\n";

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

    svfloat32_t acc = svdup_f32(c_init);
    acc = svbfdot_f32(acc, a_vec, b_vec); // acc += 1*1 + 0*0

    float d11;
    svst1(pg_f32, &d11, acc);
    uint32_t d_bits = f32_to_bits(d11);

    // Expected result: 2^-24
    float expected = std::ldexp(1.0f, -24);
    uint32_t expected_bits = f32_to_bits(expected);

    std::cout << "Check results...\n===========================================================\n";
    std::cout << "d11 = " << d11 << " raw bits: " << std::bitset<32>(d_bits) << " : 0x" << std::hex << d_bits << std::dec << "\n";
    std::cout << "Expected (2^-24) = " << expected << " raw bits: " << std::bitset<32>(expected_bits) << " : 0x" << std::hex << expected_bits << std::dec << "\n";
    std::cout << "===========================================================\n";

    if (d_bits == expected_bits) {
        std::cout << "Result==> At least one guard bit preserved (T_1_bit)\n";
    } else {
        std::cout << "Result==> No extra guard bit preserved\n";
    }

    std::cout << "Done\n";
    return 0;
}

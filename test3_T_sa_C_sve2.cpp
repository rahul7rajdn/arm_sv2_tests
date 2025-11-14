// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_sa_dot.cpp -o test_T_sa_dot
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

#define K 2

static uint32_t f32_to_bits(float f) {
    uint32_t raw;
    std::memcpy(&raw, &f, sizeof(raw));
    return raw;
}

static float bf16_bits_to_f32(uint16_t bf16_bits) {
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f;
    std::memcpy(&f, &raw, sizeof(f));
    return f;
}

static __bf16 bf16_from_bits(uint16_t bits){
    __bf16 v;
    std::memcpy(&v, &bits, sizeof(bits));
    return v;
}

int main() {
    std::cout << "=========================================\n";
    std::cout << "T_sa (SVE2 + BF16 BFDOT) — accumulator seeded with subnormal\n";
    std::cout << "=========================================\n";
    std::cout << "Data type: bf16 * bf16 -> float (accumulation in FP32)\n";
    std::cout << "Shape: [1, " << K << "] x [" << K << ", 1]\n\n";

    // A,B all zeros (BF16)
    alignas(64) uint16_t A_bits[K];
    alignas(64) uint16_t B_bits[K];
    for (int kk = 0; kk < K; ++kk) {
        A_bits[kk] = 0x0000u;
        B_bits[kk] = 0x0000u;
    }

    // Seed FP32 accumulator with a subnormal
    float seed_val = std::ldexp(1.0f, -127); // FP32 subnormal
    alignas(64) float C_seed[1]{seed_val};

    // Print raw bits for A, B, C
    std::cout << "A[0] : " << std::scientific << bf16_bits_to_f32(A_bits[0]) << "\n";
    std::cout << "B[0] : " << std::scientific << bf16_bits_to_f32(B_bits[0]) << "\n";
    std::cout << "C[0] (seed) : " << std::scientific << C_seed[0] << "\n";

    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << " : 0x" << std::hex << A_bits[0] << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(B_bits[0]) << " : 0x" << std::hex << B_bits[0] << "\n";
    std::cout << "C[0] raw bits (FP32) : " << std::bitset<32>(f32_to_bits(C_seed[0])) << " : 0x" << std::hex << f32_to_bits(C_seed[0]) << std::dec << "\n";

    // Prepare lanes
    alignas(64) __bf16 a_lane[K];
    alignas(64) __bf16 b_lane[K];
    for (int kk = 0; kk < K; ++kk) {
        std::memcpy(&a_lane[kk], &A_bits[kk], sizeof(uint16_t));
        std::memcpy(&b_lane[kk], &B_bits[kk], sizeof(uint16_t));
    }

    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0, (uint64_t)K);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0, (uint64_t)1);

    svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lane);
    svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lane);

    svfloat32_t acc = svld1(pg_f32, C_seed); // pre-seed accumulator
    acc = svbfdot_f32(acc, a_vec, b_vec);    // A=B=0, so acc should remain seed

    float d11;
    svst1(pg_f32, &d11, acc);

    uint32_t d11_bits = f32_to_bits(d11);
    uint32_t exp_bits = f32_to_bits(seed_val);

    std::cout << "Result d11 (FP32)      : " << std::scientific << d11 << "\n";
    std::cout << "Result d11 raw (FP32)  : " << std::bitset<32>(d11_bits) << " : 0x" << std::hex << d11_bits << std::dec << "\n";
    std::cout << "Expected raw (FP32)    : " << std::bitset<32>(exp_bits) << " : 0x" << std::hex << exp_bits << std::dec << "\n\n";

    if (d11_bits == exp_bits) {
        std::cout << "Result ==> accumulation preserved FP32 subnormal of C (T_sa)\n";
    } else {
        std::cout << "Result ==>  accumulation did not preserve FP32 subnormal of C (T_sa)\n";
    }

    std::cout << "Done\n";
    return 0;
}

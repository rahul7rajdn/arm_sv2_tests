#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <iomanip>

#define M 4
#define N 4
#define K 4

static uint32_t f32_to_bits(float f) {
    uint32_t raw;
    std::memcpy(&raw, &f, sizeof(raw));
    return raw;
}

int main() {
    std::cout << "=========================================\n";
    std::cout << "T_sa (SVE2 + BF16 BFMMLA) — accumulator seeded with subnormal\n";
    std::cout << "=========================================\n";
    std::cout << "Data type: bf16 * bf16 -> float (accumulation in FP32)\n";
    std::cout << "Shape: [" << M << ", " << K << "] x [" << K << ", " << N << "]\n\n";

    // A,B all zeros (BF16)
    alignas(64) __bf16 a_lane[K];
    alignas(64) __bf16 b_lane[K];
    for (int kk = 0; kk < K; ++kk) {
        uint16_t z = 0x0000u;
        std::memcpy(&a_lane[kk], &z, sizeof(z));
        std::memcpy(&b_lane[kk], &z, sizeof(z));
    }

    // Seed the FP32 accumulator vector with a subnormal in the first active lane.
    // This mirrors AMX loading C tile with subnormals before dpbf16ps.
    alignas(64) float C_seed[K];
    for (int kk = 0; kk < K; ++kk) C_seed[kk] = 0.0f;
    C_seed[0] = std::ldexp(1.0f, -127);  // FP32 subnormal (0x00010000)

    // Predicates enabling first K lanes
    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0, (uint64_t)K);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0, (uint64_t)K);

    // Load A,B (bf16) and accumulator (fp32)
    svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lane);
    svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lane);
    svfloat32_t  acc   = svld1(pg_f32, C_seed);     // critical: pre-seed accumulator

    // Perform BF16×BF16 -> FP32 FMA: acc += A * B  (A=B=0 => acc should remain the seeded subnormal)
    acc = svbfmmla_f32(acc, a_vec, b_vec);

    // Reduce active lanes to produce d11 (inner product for one output element)
    float d11 = svaddv_f32(pg_f32, acc);

    // Report and verdict
    uint32_t d11_bits = f32_to_bits(d11);
    uint32_t exp_bits = f32_to_bits(std::ldexp(1.0f, -127));

    std::cout << "Seed C[0] (FP32)       : " << std::scientific << C_seed[0] << "\n";
    std::cout << "Seed C[0] raw (FP32)   : " << std::bitset<32>(f32_to_bits(C_seed[0])) << "\n";
    std::cout << "Result d11 (FP32)      : " << std::scientific << d11 << "\n";
    std::cout << "Result d11 raw (FP32)  : " << std::bitset<32>(d11_bits) << "\n";
    std::cout << "Expected raw (FP32)    : " << std::bitset<32>(exp_bits) << "\n\n";

    if (d11_bits == exp_bits) {
        std::cout << "Result ==>  accumulation preserved FP32 subnormal (T_sa)\n";
    } else {
        std::cout << "Result ==> accumulation did not preserve FP32 subnormal (T_sa)\n";
    }

    return 0;
}

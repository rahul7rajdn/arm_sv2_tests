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

// Reinterpret bf16 bits as float32 (upper 16 bits placed, lower 16 zero)
static float bf16_bits_to_f32(uint16_t bf16_bits) {
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f;
    std::memcpy(&f, &raw, sizeof(raw));
    return f;
}

int main() {
    std::cout << "=========================================\n";
    std::cout << "Matrix multiplication with Arm SVE2 BF16\n";
    std::cout << "=========================================\n";
    std::cout << "Data type: bf16 * bf16 -> float\n";
    std::cout << "Shape: [" << M << ", " << K << "] x [" << K << ", " << N << "]\n";

    // Buffers: store A/B in raw bf16 bit patterns to avoid host conversions
    alignas(64) uint16_t A_bits[M * K];
    alignas(64) uint16_t B_bits[K * N];
    alignas(64) float     C[M * N];

    // Init
    std::memset(A_bits, 0, sizeof(A_bits));
    std::memset(B_bits, 0, sizeof(B_bits));
    std::fill_n(C, M * N, 0.0f);

    // T_si_no: subnormal BF16 in A, normal BF16 in B, C=0

    A_bits[0] = 0x0001u; //__bf16(ldexpf(1.0f, -133));
    B_bits[0] = 0x3F80u; //__bf16(1.0); 



    C[0] = 0.0f;

    // Prints 
    float A0f = bf16_bits_to_f32(A_bits[0]);
    float B0f = bf16_bits_to_f32(B_bits[0]);

    std::cout << "A[0] : " << std::scientific << A0f << "\n";
    std::cout << "B[0] : " << std::scientific << B0f << "\n";
    std::cout << "C[0] : " << std::scientific << C[0] << "\n";

    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << " : 0x" << std::hex << A_bits[0]  <<  "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(B_bits[0]) << " : 0x" << std::hex << B_bits[0]  << "\n";

/*

    A_bits[0] = __bf16(ldexp(1., -133));
    B_bits[0] = __bf16(1.0); 
    C[0] = 0.0f;

     A0f = bf16_bits_to_f32(A_bits[0]);
     B0f = bf16_bits_to_f32(B_bits[0]);

    std::cout << "A[0] : " << std::scientific << A0f << "\n";
    std::cout << "B[0] : " << std::scientific << B0f << "\n";
    std::cout << "C[0] : " << std::scientific << C[0] << "\n";

    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(B_bits[0]) << "\n";

*/
    uint32_t c0raw_pre;
    std::memcpy(&c0raw_pre, &C[0], sizeof(c0raw_pre));
    std::cout << "C[0] raw bits (FP32) : " << std::bitset<32>(c0raw_pre) << "\n";

    // Prepare per-lane __bf16 arrays for a single inner-product column (first column)
    alignas(64) __bf16 a_lane[K];
    alignas(64) __bf16 b_lane[K];

    for (int kk = 0; kk < K; ++kk) {
        uint16_t a_bits = A_bits[0 * K + kk];     // row 0, col kk
        uint16_t b_bits = B_bits[kk * N + 0];     // row kk, col 0
        std::memcpy(&a_lane[kk], &a_bits, sizeof(a_bits));
        std::memcpy(&b_lane[kk], &b_bits, sizeof(b_bits));
    }

    // Predicates enabling first K lanes
    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0, (uint64_t)K);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0, (uint64_t)K);

    // Load bf16 lanes
    svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lane);
    svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lane);

    // Accumulator vector
    svfloat32_t acc = svdup_n_f32(0.0f);

    // BF16×BF16 → FP32 fused multiply-add (acc += A * B)
    acc = svbfmmla_f32(acc, a_vec, b_vec);

    // Horizontal sum across first K lanes (inner product for one output element)
    float sum = svaddv_f32(pg_f32, acc);

    // Store to C[0]
    C[0] = sum;

    // Check results (bitwise compare to expected FP32 ldexp(1., -133))
    std::cout << "compute GEMM with SVE2 impl...\n";
    std::cout << "Check results...\n";
    std::cout << "===========================================================\n";

    uint32_t c0raw_post;
    std::memcpy(&c0raw_post, &C[0], sizeof(c0raw_post));
    std::cout << "C[0] = " << std::hex << C[0] << std::dec << "\n";
    std::cout << "C[0] raw bits (FP32) : " << std::bitset<32>(c0raw_post) << " : " << std::hex << c0raw_post << "\n";

    float expected_f32 = std::ldexp(1.0f, -133);
    uint32_t expected_bits;
    std::memcpy(&expected_bits, &expected_f32, sizeof(expected_bits));
    std::cout << "ldexp(1., -133) (FP32): " << std::bitset<32>(expected_bits) << " : " << std::hex << expected_f32 << "\n";

    double expected_f64 = std::ldexp(1.0, -133);
    uint64_t expected_bits64;
    std::memcpy(&expected_bits64, &expected_f64, sizeof(expected_bits64));
    std::cout << "ldexp(1., -133) (FP64): " << std::bitset<64>(expected_bits64) << " : " << std::hex << expected_f64 << "\n";

    if (C[0] == expected_f32) {
        std::cout << "Result ==> Support subnormal inputs for A.\n";
    } else {
        std::cout << "Result ==> Does not support subnormal inputs for A.\n";
    }

    std::cout << "Done\n";
    return 0;
}

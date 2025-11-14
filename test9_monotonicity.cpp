// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_monotonicity_sve2.cpp -o test_monotonicity_sve2
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

using FP32 = float;

static uint32_t f32_to_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return raw; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v, &bits, sizeof(bits)); return v; }

// One BF16 dot-product accumulate over 2 lanes: acc += a0*b0 + a1*b1
static float dot2_acc(__bf16 a0, __bf16 a1, __bf16 b0, __bf16 b1, float acc_in){
    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0,(uint64_t)2);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0,(uint64_t)1);
    alignas(64) __bf16 A[2]{a0,a1}, B[2]{b0,b1};
    svbfloat16_t av = svld1_bf16(pg_b16, A);
    svbfloat16_t bv = svld1_bf16(pg_b16, B);
    svfloat32_t acc = svdup_f32(acc_in);
    acc = svbfdot_f32(acc, av, bv);
    float out; svst1(pg_f32, &out, acc); return out;
}

int main(){
    std::cout << "========================== Test monotonicity: multi-term addition (SVE2 BF16) ==========================\n";
    std::cout << std::hexfloat;

    // Build BF16 constants
    const uint16_t one_bf16 = f32_to_bf16_bits(1.0f);
    __bf16 ONE = bf16_from_bits(one_bf16);

    // We will add eight terms of (1.0 * 1.0) via four dot2_acc calls (each adds two terms)
    auto add_two_ones = [&](float acc){ return dot2_acc(ONE, ONE, ONE, ONE, acc); };

    // c values
    float c_small = std::ldexp(1.0f, 25) - std::ldexp(1.0f, 1); // 2^25 - 2
    float c_large = std::ldexp(1.0f, 25);                      // 2^25

    // Accumulate eight ones on top of each c
    auto accumulate_eight = [&](float c){
        float acc = c;
        acc = add_two_ones(acc); // +2
        acc = add_two_ones(acc); // +2 (total +4)
        acc = add_two_ones(acc); // +2 (total +6)
        acc = add_two_ones(acc); // +2 (total +8)
        return acc;
    };

    float smaller_c = accumulate_eight(c_small);
    float larger_c  = accumulate_eight(c_large);

    uint32_t small_bits = f32_to_bits(smaller_c);
    uint32_t large_bits = f32_to_bits(larger_c);

    std::cout << "smaller_c = " << smaller_c << " [0x" << std::hex << small_bits << "]\n";
    std::cout << "larger_c  = " << larger_c  << " [0x" << std::hex << large_bits << "]\n" << std::dec;
    std::cout << "==========================================================\n";

    if (smaller_c <= larger_c){
        std::cout << "Result ==> Monotonicity is preserved.\n";
    } else {
        std::cout << "Result ==> Monotonicity is NOT preserved.\n";
    }
    std::cout << "==========================================================\n";

    return 0;
}


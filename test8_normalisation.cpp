// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_norm_behavior_sve2.cpp -o test_norm_behavior_sve2
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

using FP32 = float;

static uint32_t f32_to_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return raw; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }

// GCC: __bf16 is 2 bytes; construct directly
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v, &bits, sizeof(bits)); return v; }

static float dot_once(__bf16 a0, __bf16 a1, __bf16 b0, __bf16 b1, float c){
    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0,(uint64_t)2);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0,(uint64_t)1);
    alignas(64) __bf16 A[2]{a0,a1}, B[2]{b0,b1};
    svbfloat16_t av = svld1_bf16(pg_b16, A);
    svbfloat16_t bv = svld1_bf16(pg_b16, B);
    svfloat32_t acc = svdup_f32(c);
    acc = svbfdot_f32(acc, av, bv);
    float d; svst1(pg_f32, &d, acc); return d;
}

int main(){
    std::cout << "========================== Test: normalize once vs normalize partial sums (SVE2 BF16) ==========================\n";
    std::cout << std::hexfloat;

    // Build BF16 constants from FP32
    const uint16_t one_bits   = f32_to_bf16_bits(1.0f);          // BF16(1.0)
    const uint16_t e23_bits   = f32_to_bf16_bits(std::ldexp(1.0f,-23));
    const uint16_t e24_bits   = f32_to_bf16_bits(std::ldexp(1.0f,-24));
    const uint16_t e25_bits   = f32_to_bf16_bits(std::ldexp(1.0f,-25));

    __bf16 ONE  = bf16_from_bits(one_bits);
    __bf16 E23  = bf16_from_bits(e23_bits);
    __bf16 E24  = bf16_from_bits(e24_bits);
    __bf16 E25  = bf16_from_bits(e25_bits);

    // RNTE-oriented branch: probe normalization point by crafted mix
    // Setup mirrors your GPU test:
    // a0*b0 = 2^-23 * 1
    // a1*b1 = 2^-25 * 1
    // + another 2^-25 term via second lane or by swapping as needed
    // c = 1 - 2^-24
    // Expected:
    //  - Normalize partial sums early → 1.0 (crumbs collapse against c)
    //  - Normalize once at the end    → 1.0 + 2^-23 (crumbs survive net effect)
    float c = 1.0f - std::ldexp(1.0f, -24);
    float out = dot_once(E23, E25, ONE, ONE, c);
    // Add the second 2^-25 crumb via another dot (isolates temporal order)
    out = dot_once(E25, bf16_from_bits(0), ONE, bf16_from_bits(0), out);

    uint32_t out_bits = f32_to_bits(out);
    uint32_t one_f32  = f32_to_bits(1.0f);
    uint32_t up_e23   = f32_to_bits(1.0f + std::ldexp(1.0f, -23));

    std::cout << "Result out = " << out << " raw=0x" << std::hex << out_bits << std::dec << "\n";

    if(out_bits == one_f32){
        std::cout << "Conclusion: Normalize partial sums (intermediate rounding/normalization discards crumbs).\n";
    } else if(out_bits == up_e23){
        std::cout << "Conclusion: Normalize once at the end (crumbs preserved until final rounding).\n";
    } else {
        std::cout << "Conclusion: Unexpected neighbor; inspect and adjust operands/order to refine classification.\n";
    }

    // Optional: RNTE + sticky-bit behavior probe
    // If you want to explicitly test stickiness: compare two orders
    // Order A: tiny+tiny then c
    float accA = dot_once(E25, E25, ONE, ONE, 0.0f);
    accA = dot_once(bf16_from_bits(0), bf16_from_bits(0), bf16_from_bits(0), bf16_from_bits(0), c + accA);

    // Order B: c first, then tiny+tiny
    float accB = c;
    accB = dot_once(E25, E25, ONE, ONE, accB);

    uint32_t bitsA = f32_to_bits(accA);
    uint32_t bitsB = f32_to_bits(accB);
    std::cout << "Order A accA=" << accA << " [0x" << std::hex << bitsA << "] "
              << " Order B accB=" << accB << " [0x" << std::hex << bitsB << "]" << std::dec << "\n";
    std::cout << "==========================================================\n";

    if(bitsA == bitsB){
        std::cout << "Result ==> Order-independence observed under RNTE; suggests preserved precision or sticky accumulation in FP32 accumulator.\n";
    } else {
        std::cout << "Result ==> Order sensitivity observed; suggests partial-sum normalization/rounding affects crumbs.\n";
    }
    std::cout << "==========================================================\n";

    return 0;
}


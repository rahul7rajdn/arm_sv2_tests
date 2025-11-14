// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_min_unit_width_sve2.cpp -o test_min_unit_width_sve2
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>

using FP32 = float;

static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(bits)); return v; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static uint32_t f32_to_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return raw; }

// One BF16 dot-product accumulate: d = a0*b0 + a1*b1 + c
static float run_dot(__bf16 a0, __bf16 a1, __bf16 b0, __bf16 b1, float c){
    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0,(uint64_t)2);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0,(uint64_t)1);
    alignas(64) __bf16 a_lanes[2]{a0,a1}, b_lanes[2]{b0,b1};
    svbfloat16_t av = svld1_bf16(pg_b16, a_lanes);
    svbfloat16_t bv = svld1_bf16(pg_b16, b_lanes);
    svfloat32_t acc = svdup_f32(c);
    acc = svbfdot_f32(acc, av, bv);
    float d; svst1(pg_f32, &d, acc); return d;
}

int main(){
    std::cout << "========================= Test FMA unit width (minimum unit to preserve precision) =========================\n";
    std::cout << std::scientific;

    const uint16_t one16 = f32_to_bf16_bits(1.0f);
    const uint16_t eps24 = f32_to_bf16_bits(std::ldexp(1.0f, -24));

    // Baseline: sum_c = 1.0 + 2^-24 + 2^-24 = 1.0 + 2^-23
    float sum_c = run_dot(bf16_from_bits(eps24), bf16_from_bits(eps24),
                          bf16_from_bits(one16), bf16_from_bits(one16),
                          /*c=*/1.0f);

    // We’ll now probe unit width by iteratively placing a single 2^-24 term in one pair
    // and reset previous pair to zeros, while keeping c=1.0. If the unit width cannot
    // keep 2^-24, the result will drop to 1.0; otherwise it remains 1.0 + 2^-23 in our constructed two-term baseline.
    int min_preserve_uint = 1;
    int index = 1;
    bool broke = false;

    // Start with c=1.0, pair0=(2^-24)*1, pair1=(2^-24)*1
    // Then, sweep up to index<16, emulating widening the “unit” by reassigning pairs.
    for(index = 1; index < 16; ++index){
        // Reset accumulator to 1.0 and clear previous pair
        float c = 1.0f;

        // Previous pair zeroed (simulating moving the active 2^-24 contribution farther away)
        __bf16 a_prev = bf16_from_bits(0x0000);
        __bf16 b_prev = bf16_from_bits(0x0000);

        // Current pair: put one 2^-24 * 1.0 into the dot
        __bf16 a_cur = bf16_from_bits(eps24);
        __bf16 b_cur = bf16_from_bits(one16);

        // Compute result for this “unit width”
        float d = run_dot(a_prev, a_cur, b_prev, b_cur, c);

        // Print raw bits for debugging
        uint32_t d_bits = f32_to_bits(d);
        std::cout << "index=" << index << " d=" << d << " raw=0x" << std::hex << d_bits << std::dec << "\n";

        // Decision:
        // - If d == 1.0, the 2^-24 contribution was not preserved at this unit width → break, report index.
        // - If d != 1.0 + 2^-23 and not 1.0, we’re in an unexpected regime.
        if (d == 1.0f){
            broke = true;
            break;
        } else {
            float expect = 1.0f + std::ldexp(1.0f, -23);
            if (d != expect){
                std::cout << "Not fall in any cases, need to rethink.\n";
                std::cout << "h_c[0] = 0x" << std::hex << d_bits << std::dec << "\n";
            }
        }
    }

    if(broke && index < 16){
        std::cout << "The FMA unit width is " << index << "\n";
        min_preserve_uint = index;
    } else if(!broke){
        std::cout << "The FMA unit width is larger than 16.\n";
        min_preserve_uint = 16;
    }

    // If previous classification indicated order sensitivity (case2/case3),
    // you would conclude unit width = 1 (no FMA feature). For SVE2, your
    // earlier result indicated order-neutral with small-first grouping, so
    // this probe maps the effective preservation width.

    return 0;
}


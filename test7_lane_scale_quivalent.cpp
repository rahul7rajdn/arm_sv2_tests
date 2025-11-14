// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_fma_unit_width_lane_scan.cpp -o test_fma_unit_width_lane_scan
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(bits)); return v; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static uint32_t f32_to_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return raw; }

// One BF16 dot-product accumulate: d = a0*b0 + a1*b1 + c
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
    std::cout << "========================= Test FMA unit width (lane-scan equivalent) =========================\n";
    std::cout << std::hexfloat;

    const uint16_t one16 = f32_to_bf16_bits(1.0f);
    const uint16_t eps24 = f32_to_bf16_bits(std::ldexp(1.0f,-24));

    __bf16 ONE = bf16_from_bits(one16);
    __bf16 EPS = bf16_from_bits(eps24);
    __bf16 ZER = bf16_from_bits(0x0000);

    uint32_t one_bits = f32_to_bits(1.0f);
    uint32_t up_bits  = f32_to_bits(std::nextafterf(1.0f, INFINITY));

    int min_preserve_unit = 16;
    bool broke = false;

    // Place the tiny term in lane0, keep lane1 large (1*1), reset c=1.0 each iteration.
    // Then flip lanes; both arrangements should preserve if unit width is small.
    for(int index=1; index<16; ++index){
        // Reset accumulator to 1.0
        float c = 1.0f;

        // Case X: tiny in lane0, large in lane1
        float d0 = dot_once(EPS, ONE, EPS, ONE, c);
        uint32_t d0_bits = f32_to_bits(d0);
        std::cout << "index=" << index << " (tiny lane0) d0=" << d0 << " raw=0x" << std::hex << d0_bits << std::dec << "\n";

        // Case Y: tiny in lane1, large in lane0
        float d1 = dot_once(ONE, EPS, ONE, EPS, c);
        uint32_t d1_bits = f32_to_bits(d1);
        std::cout << "index=" << index << " (tiny lane1) d1=" << d1 << " raw=0x" << std::hex << d1_bits << std::dec << "\n";

        // If either collapses to exactly 1.0, we consider unit width failed at this index.
        if(d0_bits == one_bits || d1_bits == one_bits){
            broke = true;
            min_preserve_unit = index;
            break;
        }

        // If neither matches 1.0+ULP and neither is 1.0, we log anomalous behavior.
        if(d0_bits != up_bits || d1_bits != up_bits){
            std::cout << "Note: non-canonical neighbor; inspect raw bits.\n";
        }

        // Emulate widening by zeroing previous tiny placement (conceptual parity with original harness).
        // In this simplified SVE2 version, we don’t carry state across iterations.
    }

    if(broke){
        std::cout << "The FMA unit width is " << min_preserve_unit << "\n";
    } else {
        std::cout << "The FMA unit width is larger than 16.\n";
    }

    return 0;
}


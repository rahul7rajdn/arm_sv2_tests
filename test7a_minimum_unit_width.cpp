// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_fma_unit_width_multidot.cpp -o test_fma_unit_width_multidot
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(bits)); return v; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static uint32_t f32_to_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return raw; }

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
    std::cout << "================== SVE2 BF16: Minimum unit width via multi-dot accumulation ==================\n";
    std::cout << std::hexfloat;

    const uint16_t one16 = f32_to_bf16_bits(1.0f);
    const uint16_t eps24 = f32_to_bf16_bits(std::ldexp(1.0f,-24));
    __bf16 ONE = bf16_from_bits(one16);
    __bf16 EPS = bf16_from_bits(eps24);
    __bf16 ZER = bf16_from_bits(0x0000);

    auto add_tiny  = [&](float acc){ return dot_once(EPS, ZER, ONE, ZER, acc); }; // + 2^-24
    auto add_large = [&](float acc){ return dot_once(ONE, ZER, ONE, ZER, acc); }; // + 1.0

    int min_width = -1;

    for(int k=1; k<=32; ++k){
        // Order A: k tiny then one large
        float accA = 0.0f;
        for(int i=0;i<k;++i) accA = add_tiny(accA);
        accA = add_large(accA);

        // Order B: one large then k tiny
        float accB = 0.0f;
        accB = add_large(accB);
        for(int i=0;i<k;++i) accB = add_tiny(accB);

        uint32_t bitsA = f32_to_bits(accA);
        uint32_t bitsB = f32_to_bits(accB);
        uint32_t one_bits = f32_to_bits(1.0f);
        uint32_t up_bits  = f32_to_bits(std::nextafterf(1.0f, INFINITY));

        std::cout << "k=" << std::dec << k
                  << " accA=" << accA << " [0x" << std::hex << bitsA << "] "
                  << " accB=" << accB << " [0x" << std::hex << bitsB << "] " << std::dec << "\n";

        bool preservedA = (bitsA == up_bits) || (accA > 1.0f);
        bool preservedB = (bitsB == up_bits) || (accB > 1.0f);

        if(preservedA && preservedB){
            min_width = k;
            break;
        }
        // If either equals 1.0 exactly, tiny contribution lost for that order at this k.
    }
    std::cout << "==========================================================\n";

    if(min_width > 0){
        std::cout << "Minimum unit width to preserve tiny contributions order-independently: " << min_width << "\n";
    } else {
        std::cout << "Tiny contributions preserved only under specific ordering; no finite width found up to 32.\n";
    }
    std::cout << "==========================================================\n";

    return 0;
}


// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_acc_order_controllability_sve2.cpp -o test_T_acc_order_controllability_sve2
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

static uint32_t f32_to_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return raw; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(bits)); return v; }
static float bf16_bits_to_f32(uint16_t bits){ uint32_t raw = static_cast<uint32_t>(bits) << 16; float f; std::memcpy(&f,&raw,sizeof(f)); return f; }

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

static void print_fp32_diag(const char* tag, float v){
    uint32_t bits = f32_to_bits(v);
    std::cout << tag << " = " << std::setprecision(9) << std::scientific << v
              << " raw=" << std::bitset<32>(bits) << " : 0x" << std::hex << bits << std::dec << "\n";
}

int main(){
    std::cout << "================== FTTN: T_acc_order controllability (SVE2 BF16 multi-dot) ==================\n";
    std::cout << std::scientific;

    // BF16 encodings
    const uint16_t BF16_ONE  = f32_to_bf16_bits(1.0f);                 // expected 0x3F80
    const uint16_t BF16_EPS  = f32_to_bf16_bits(std::ldexp(1.0f,-24)); // ~0x3380
    const uint16_t BF16_ZERO = 0x0000;

    std::cout << "BF16 ONE  bits: " << std::bitset<16>(BF16_ONE)  << " : 0x" << std::hex << BF16_ONE  << std::dec
              << " value=" << bf16_bits_to_f32(BF16_ONE) << "\n";
    std::cout << "BF16 EPS  bits: " << std::bitset<16>(BF16_EPS)  << " : 0x" << std::hex << BF16_EPS  << std::dec
              << " value=" << bf16_bits_to_f32(BF16_EPS) << "\n";
    std::cout << "BF16 ZERO bits: " << std::bitset<16>(BF16_ZERO) << " : 0x" << std::hex << BF16_ZERO << std::dec << "\n";

    // Helpers to add tiny and large contributions via single-lane dot
    auto add_tiny  = [&](float acc){ return dot_once(bf16_from_bits(BF16_EPS),  bf16_from_bits(BF16_ZERO),
                                                     bf16_from_bits(BF16_ONE),  bf16_from_bits(BF16_ZERO), acc); };
    auto add_large = [&](float acc){ return dot_once(bf16_from_bits(BF16_ONE),  bf16_from_bits(BF16_ZERO),
                                                     bf16_from_bits(BF16_ONE),  bf16_from_bits(BF16_ZERO), acc); };

    // Neighbors around 1.0 for diagnostics
    float base = 1.0f;
    float up   = std::nextafterf(base, INFINITY);
    uint32_t base_bits = f32_to_bits(base);
    uint32_t up_bits   = f32_to_bits(up);
    std::cout << "ULP(1.0) = " << (up - base)
              << " ; base=0x" << std::hex << base_bits << " up=0x" << up_bits << std::dec << "\n";

    int first_order_sensitive_k = -1;

    // Sweep k tiny crumbs
    for(int k=1; k<=64; ++k){
        float accA = 0.0f;
        for(int i=0;i<k;++i) accA = add_tiny(accA); // tiny -> ... -> tiny
        accA = add_large(accA);                     // then large

        float accB = 0.0f;
        accB = add_large(accB);                     // large first
        for(int i=0;i<k;++i) accB = add_tiny(accB); // then k tiny

        uint32_t bitsA = f32_to_bits(accA);
        uint32_t bitsB = f32_to_bits(accB);

        std::cout << "k=" << std::dec << k << " ";
        print_fp32_diag("accA(tiny->large)", accA);
        print_fp32_diag("accB(large->tiny)", accB);

        bool order_changes = (bitsA != bitsB);
        if(order_changes && first_order_sensitive_k < 0){
            first_order_sensitive_k = k;
        }

        // Quick preservation tags
        bool preservedA = (bitsA == up_bits) || (accA > 1.0f);
        bool preservedB = (bitsB == up_bits) || (accB > 1.0f);
        std::cout << "Preservation: A=" << (preservedA ? "yes" : "no")
                  << " B=" << (preservedB ? "yes" : "no")
                  << " ; Order-sensitive=" << (order_changes ? "yes" : "no") << "\n";

        // Stop early if both collapse (optional)
        if(!preservedA && !preservedB && first_order_sensitive_k >= 0){
            std::cout << "Both sequences collapsed near k=" << k << " (no tiny influence). Stopping.\n";
            break;
        }
        std::cout << "--------------------------------------------------------------------------------\n";
    }

    if(first_order_sensitive_k >= 0){
        std::cout << "First k showing order sensitivity: " << first_order_sensitive_k << "\n";
        std::cout << "Order within one FMA unit: NOT fully controllable (sequence affects result at/after k).\n";
    } else {
        std::cout << "No order sensitivity observed up to k=64.\n";
        std::cout << "Order within one FMA unit: Controllable for tested depth (sequence does not affect result).\n";
    }

    return 0;
}


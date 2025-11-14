// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_bits_fin_rnd_tie_sweep.cpp -o test_T_bits_fin_rnd_tie_sweep
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

static uint32_t f32_to_bits(float f){ uint32_t r; std::memcpy(&r,&f,sizeof(r)); return r; }
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(bits)); return v; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static float bf16_bits_to_f32(uint16_t bf16_bits){
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f; std::memcpy(&f,&raw,sizeof(f)); return f;
}

struct Case { uint16_t b0; uint16_t b1; const char* label; };

int main(){
    std::cout << std::scientific;

    // Base and neighbors at 2.0
    float base = 2.0f;
    float up   = std::nextafterf(base, INFINITY);
    float down = std::nextafterf(base, -INFINITY);
    float ulp  = up - base;           // ULP(2.0) = 2^-22
    float half = 0.5f * ulp;          // half ULP = 2^-23

    uint32_t base_bits = f32_to_bits(base);
    uint32_t up_bits   = f32_to_bits(up);
    uint32_t down_bits = f32_to_bits(down);

    std::cout << "ULP(2.0)  = " << ulp  << " : 0x" << std::hex << f32_to_bits(ulp)  << std::dec << "\n";
    std::cout << "Half ULP  = " << half << " : 0x" << std::hex << f32_to_bits(half) << std::dec << "\n";
    std::cout << "base_bits : " << std::bitset<32>(base_bits) << " : 0x" << std::hex << base_bits << std::dec << "\n";
    std::cout << "up_bits   : " << std::bitset<32>(up_bits)   << " : 0x" << std::hex << up_bits   << std::dec << "\n";
    std::cout << "down_bits : " << std::bitset<32>(down_bits) << " : 0x" << std::hex << down_bits << std::dec << "\n\n";

    // A lanes: both 1.0, so each lane contributes its BF16 value directly (1.0 * b)
    uint16_t A_bits[2] = { f32_to_bf16_bits(1.0f), f32_to_bf16_bits(1.0f) };
    std::cout << "A[0] : " << bf16_bits_to_f32(A_bits[0]) << "\n";
    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << " : 0x" << std::hex << A_bits[0] << std::dec << "\n";
    std::cout << "A[1] : " << bf16_bits_to_f32(A_bits[1]) << "\n";
    std::cout << "A[1] raw bits (BF16) : " << std::bitset<16>(A_bits[1]) << " : 0x" << std::hex << A_bits[1] << std::dec << "\n";

    // Base BF16 crumb (half ULP) and residual candidates (± tiny)
    uint16_t half_bits = f32_to_bf16_bits(half);        // expected 0x3400
    float    half_val  = bf16_bits_to_f32(half_bits);

    // Residual options: encoded BF16 values near ~2^-24 (~0x3380), ~2^-25 (~0x3340), and 0
    Case cases[] = {
        { half_bits, f32_to_bf16_bits(+std::ldexp(1.0f, -24)), "half + 2^-24" },
        { half_bits, f32_to_bf16_bits(-std::ldexp(1.0f, -24)), "half - 2^-24" },
        { half_bits, f32_to_bf16_bits(+std::ldexp(1.0f, -25)), "half + 2^-25" },
        { half_bits, f32_to_bf16_bits(-std::ldexp(1.0f, -25)), "half - 2^-25" },
        { half_bits, f32_to_bf16_bits(0.0f),                   "half + 0"     }
    };

    // Seed FP32 accumulator at base
    float c_seed = base;
    uint32_t c_bits = f32_to_bits(c_seed);
    std::cout << "C init (FP32) : " << c_seed
              << " raw bits: " << std::bitset<32>(c_bits) << " : 0x" << std::hex << c_bits << std::dec << "\n\n";

    for (const auto& cs : cases) {
        std::cout << "================ " << cs.label << " ================\n";

        // Prepare lanes
        alignas(64) __bf16 a_lanes[2], b_lanes[2];
        std::memcpy(&a_lanes[0], &A_bits[0], sizeof(uint16_t));
        std::memcpy(&a_lanes[1], &A_bits[1], sizeof(uint16_t));
        std::memcpy(&b_lanes[0], &cs.b0,     sizeof(uint16_t));
        std::memcpy(&b_lanes[1], &cs.b1,     sizeof(uint16_t));

        svbool_t pg_b16 = svwhilelt_b16((uint64_t)0,(uint64_t)2);
        svbool_t pg_f32 = svwhilelt_b32((uint64_t)0,(uint64_t)1);

        svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lanes);
        svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lanes);

        float B0_val = bf16_bits_to_f32(cs.b0);
        float B1_val = bf16_bits_to_f32(cs.b1);
        float contrib = B0_val + B1_val;

        std::cout << "B[0] : " << B0_val
                  << " raw bits (BF16) : " << std::bitset<16>(cs.b0) << " : 0x" << std::hex << cs.b0 << std::dec << "\n";
        std::cout << "B[1] : " << B1_val
                  << " raw bits (BF16) : " << std::bitset<16>(cs.b1) << " : 0x" << std::hex << cs.b1 << std::dec << "\n";
        std::cout << "Contrib (B0+B1) = " << contrib << " ; target half=" << half
                  << " ; ratio=" << (contrib/half) << "\n";

        // Accumulate BF16 dot: acc += a0*b0 + a1*b1 = B0_val + B1_val
        svfloat32_t acc = svdup_f32(c_seed);
        acc = svbfdot_f32(acc, a_vec, b_vec);

        float d;
        svst1(pg_f32, &d, acc);
        uint32_t d_bits = f32_to_bits(d);

        float delta = d - base;
        std::cout << "Result d = " << d
                  << " raw=" << std::bitset<32>(d_bits) << " : 0x" << std::hex << d_bits << std::dec << "\n";
        std::cout << "delta=" << delta << " half=" << half << " delta/half=" << (delta/half) << "\n";

        if (d_bits == base_bits) {
            std::cout << "Result==> Tie-to-even (rounded to even neighbor at 2.0)\n";
        } else if (d_bits == up_bits) {
            std::cout << "Result==> Rounded up (pre-round > base + 0.5 ULP)\n";
        } else if (d_bits == down_bits) {
            std::cout << "Result==> Rounded down (unexpected for +0.5 ULP)\n";
        } else {
            std::cout << "Result==> Non-canonical neighbor; inspect bits\n";
        }
        std::cout << "\n";
    }

    return 0;
}

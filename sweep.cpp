// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 sweep_single_lane.cpp -o sweep_single_lane
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

static uint32_t f32_to_bits(float f) {
    uint32_t raw; std::memcpy(&raw, &f, sizeof(raw)); return raw;
}
static float bf16_bits_to_f32(uint16_t bf16_bits) {
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f; std::memcpy(&f, &raw, sizeof(raw)); return f;
}
static __bf16 bf16_from_bits(uint16_t bits) {
    __bf16 v; std::memcpy(&v, &bits, sizeof(bits)); return v;
}

int main() {
    std::cout << std::scientific;

    // Base accumulator value
    float base = 2.0f;
    float ulp  = std::nextafterf(base, INFINITY) - base;
    uint32_t two_bits   = f32_to_bits(base);
    uint32_t up_bits    = f32_to_bits(std::nextafterf(base, INFINITY));
    uint32_t down_bits  = f32_to_bits(std::nextafterf(base, -INFINITY));

    std::cout << "ULP(2.0f) = " << ulp << "\n";
    std::cout << "two_bits   : " << std::bitset<32>(two_bits)  << "\n";
    std::cout << "up_bits    : " << std::bitset<32>(up_bits)   << "\n";
    std::cout << "down_bits  : " << std::bitset<32>(down_bits) << "\n\n";

    // Sweep BF16 candidates around small magnitudes (approx 2^-24 .. 2^-21)
    // You can expand/adjust this list to map the boundary more finely.
    uint16_t candidates[] = {
        0x3180, // ~2^-24 * 1.5
        0x3200, // 2^-24 * 2
        0x3240, // ~1.12e-8
        0x3250, // ~1.21e-8 (≈ 2^-23 + 2^-24 quantized)
        0x3260, // ~1.30e-8
        0x3270, // ~1.40e-8
        0x3280, // 2^-24 * 4
        0x3300, // 2^-23 * 2
        0x3380, // 2^-22
        0x3400  // 2^-21
    };

    for (uint16_t bits : candidates) {
        // Activate exactly one lane
        svbool_t pg_b16 = svwhilelt_b16((uint64_t)0, (uint64_t)1);
        svbool_t pg_f32 = svwhilelt_b32((uint64_t)0, (uint64_t)1);

        // Single-lane data: A=1.0, B=candidate, C=2.0
        alignas(64) __bf16 a_lane[1], b_lane[1];
        alignas(64) float  C_lane[1];

        a_lane[0] = bf16_from_bits(0x3F80);  // 1.0 in BF16
        b_lane[0] = bf16_from_bits(bits);    // sweep candidate
        C_lane[0] = base;                    // accumulator seed

        // Load exactly one lane
        svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lane);
        svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lane);
        svfloat32_t  acc   = svld1(pg_f32, C_lane);

        // One BF16×BF16 → FP32 FMA
        acc = svbfmmla_f32(acc, a_vec, b_vec);

        // Extract the single lane result
        float d11;
        svst1(pg_f32, &d11, acc);
        uint32_t d_bits = f32_to_bits(d11);

        // Diagnostics
        float b_expanded = bf16_bits_to_f32(bits);  // contribution since A=1
        float delta = d11 - base;
        double ratio = (ulp == 0.0f) ? 0.0 : (delta / ulp);

        std::cout << "B bits=0x" << std::hex << bits << std::dec
                  << " B≈" << b_expanded
                  << " → d11=" << d11
                  << " raw=" << std::bitset<32>(d_bits)
                  << " delta=" << delta
                  << " delta/ULP=" << ratio << " ";

        // Verdict
        if (d_bits == two_bits) {
            std::cout << "round down\n";
        } else if (d_bits == up_bits) {
            std::cout << "round up\n";
        } else if (d_bits == down_bits) {
            std::cout << "round down (below)\n";
        } else {
            std::cout << "unexpected\n";
        }
    }

    return 0;
}

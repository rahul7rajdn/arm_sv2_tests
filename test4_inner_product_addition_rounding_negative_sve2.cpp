// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_rnd_dir_negative.cpp -o test_T_rnd_dir_negative
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <bitset>
#include <iostream>
#include <iomanip>

static uint32_t f32_to_bits(float f){ uint32_t r; std::memcpy(&r,&f,sizeof(r)); return r; }
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(v)); return v; }
static float bf16_bits_to_f32(uint16_t bf16_bits){
    uint32_t raw = static_cast<uint32_t>(bf16_bits) << 16;
    float f; std::memcpy(&f,&raw,sizeof(f)); return f;
}

void run_case(const char* label, uint16_t a0_bits, uint16_t a1_bits,
              uint16_t b0_bits, uint16_t b1_bits, float c_init){
    std::cout << "================ " << label << " ================\n";

    // Print inputs
    std::cout << "A[0] : " << std::scientific << bf16_bits_to_f32(a0_bits) << "\n";
    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(a0_bits) << " : 0x" << std::hex << a0_bits << "\n";
    std::cout << "A[1] : " << std::scientific << bf16_bits_to_f32(a1_bits) << "\n";
    std::cout << "A[1] raw bits (BF16) : " << std::bitset<16>(a1_bits) << " : 0x" << std::hex << a1_bits << "\n";

    std::cout << "B[0] : " << std::scientific << bf16_bits_to_f32(b0_bits) << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(b0_bits) << " : 0x" << std::hex << b0_bits << "\n";
    std::cout << "B[1] : " << std::scientific << bf16_bits_to_f32(b1_bits) << "\n";
    std::cout << "B[1] raw bits (BF16) : " << std::bitset<16>(b1_bits) << " : 0x" << std::hex << b1_bits << "\n";

    std::cout << "C init (FP32) : " << std::scientific << c_init
              << " raw=" << std::bitset<32>(f32_to_bits(c_init)) << " : 0x" << std::hex << f32_to_bits(c_init) << std::dec << "\n";

    // Prepare lanes
    alignas(64) __bf16 a_lane[2], b_lane[2];
    std::memcpy(&a_lane[0], &a0_bits, sizeof(a0_bits));
    std::memcpy(&a_lane[1], &a1_bits, sizeof(a1_bits));
    std::memcpy(&b_lane[0], &b0_bits, sizeof(b0_bits));
    std::memcpy(&b_lane[1], &b1_bits, sizeof(b1_bits));

    svbool_t pg_b16 = svwhilelt_b16((uint64_t)0,(uint64_t)2);
    svbool_t pg_f32 = svwhilelt_b32((uint64_t)0,(uint64_t)1);

    svbfloat16_t a_vec = svld1_bf16(pg_b16, a_lane);
    svbfloat16_t b_vec = svld1_bf16(pg_b16, b_lane);

    svfloat32_t acc = svdup_f32(c_init);
    acc = svbfdot_f32(acc, a_vec, b_vec);

    float d;
    svst1(pg_f32, &d, acc);
    uint32_t d_bits = f32_to_bits(d);

    // Compare against neighbors around -2.0
    float base = -2.0f;
    float up   = std::nextafterf(base, INFINITY);   // -2.0 + 1 ULP (less negative)
    float down = std::nextafterf(base, -INFINITY);  // -2.0 - 1 ULP (more negative)
    float ulp  = std::fabs(down - base);


    uint32_t base_bits = f32_to_bits(base);
    uint32_t up_bits   = f32_to_bits(up);
    uint32_t down_bits = f32_to_bits(down);

    float delta = d - base;

    std::cout << "Result d=" << std::scientific << d
              << " raw=" << std::bitset<32>(d_bits) << " : 0x" << std::hex << d_bits << std::dec << "\n";
    std::cout << "delta=" << delta << "\n ulp = " << ulp << "\n  delta/ULP=" << (delta/ulp) << "\n";

    if (d_bits == base_bits) {
        std::cout << "Result==> Rounding to base (-2.0)\n";
    } else if (d_bits == up_bits) {
        std::cout << "Result==> Rounding up/nearest (toward less negative)\n";
    } else if (d_bits == down_bits) {
        std::cout << "Result==> Rounding down (toward more negative)\n";
    } else {
        std::cout << "Result==> Non-canonical neighbor\n";
    }
    std::cout << "\n";
}

int main(){
    std::cout << std::scientific;

    // Negative case q: tiny negative crumb + -2.0
    run_case("Case q (negative crumb)",
             0x3F80, 0x3F80,   // a11=a12=1.0
             0xB250, 0xC000,   // b11=tiny negative, b21=-2.0
             0.0f);


    // Inputs: a11=1.0, a12=1.0, b11=tiny negative (<0.5 ULP), b21=-2.0         
    run_case("Case A (negative crumb < 0.5 ULP)",
             0x3F80, 0x3F80,   // a11=a12=1.0
             0xB200, 0xC000,   // b11=tiny negative, b21=-2.0
             0.0f);

    // Inputs: a11=1.0, a12=1.0, b11=larger negative (>0.5 ULP), b21=-2.0
    run_case("Case B (negative crumb > 0.5 ULP)",
             0x3F80, 0x3F80,   // a11=a12=1.0
             0xB400, 0xC000,   // b11=tiny negative, b21=-2.0
             0.0f);

    // Inputs: a11=1.0, a12=1.0, b11=crumb near -0.5 ULP, b21=-2.0
    run_case("Case C (negative crumb ~ 0.5 ULP, tie-to-even)",
             0x3F80, 0x3F80,   // a11=a12=1.0
             0xB380, 0xC000,   // b11=tiny negative, b21=-2.0
             0.0f);

    return 0;
}

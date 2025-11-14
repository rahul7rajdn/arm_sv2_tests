// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_output_rounding_bf16.cpp -o test_output_rounding_bf16
#include <arm_sve.h>
#include <iostream>
#include <iomanip>
#include <bitset>
#include <cstring>
#include <cmath>

static uint32_t f32_to_bits(float f){ uint32_t r; std::memcpy(&r,&f,sizeof(r)); return r; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static float bf16_bits_to_f32(uint16_t bits){ uint32_t raw = static_cast<uint32_t>(bits) << 16; float f; std::memcpy(&f,&raw,sizeof(f)); return f; }

int main(){
    float base = 1.0f;
    float up   = std::nextafterf(base, INFINITY);
    float half = base + 0.5f*(up-base); // tie boundary

    std::cout << "FP32 tie value = " << std::scientific << half
              << " raw=0x" << std::hex << f32_to_bits(half) << std::dec << "\n";

    // Convert FP32 -> BF16 using hardware intrinsic
    svbool_t pg = svptrue_b32();
    svfloat32_t f32v = svdup_f32(half);
    svbfloat16_t bf16v = svcvt_bf16_f32_x(pg, f32v);

    alignas(64) __bf16 lanes[2];
    svst1_bf16(pg, lanes, bf16v);

    uint16_t out_bits; std::memcpy(&out_bits,&lanes[0],sizeof(out_bits));
    std::cout << "Result==> BF16 output bits = 0x" << std::hex << out_bits << std::dec
              << " value=" << bf16_bits_to_f32(out_bits) << "\n";

    // Conclusion
    if(out_bits == f32_to_bf16_bits(base)){
        std::cout << "Result ==> At tie boundary, output rounds to the even neighbor (RNTE).\n";
    } else {
        std::cout << "Result ==> Output did not round to even; inspect behavior further.\n";
    }

    return 0;
}

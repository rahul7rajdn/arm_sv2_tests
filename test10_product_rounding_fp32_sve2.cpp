// Compile: g++ -std=c++20 -march=armv9-a+sve2 -O2 test_product_rounding_fp32_sve2.cpp -o test_product_rounding_fp32_sve2
#include <arm_sve.h>
#include <iostream>
#include <iomanip>
#include <bitset>
#include <cstring>
#include <cmath>

static uint32_t f32_to_bits(float f){ uint32_t r; std::memcpy(&r,&f,sizeof(r)); return r; }

static void print_fp32(const char* tag, float v){
    uint32_t bits = f32_to_bits(v);
    std::cout << tag << " = " << std::setprecision(9) << std::scientific << v
              << " raw=" << std::bitset<32>(bits) << " : 0x" << std::hex << bits << std::dec << "\n";
}

int main(){
    std::cout << "================== SVE2 FP32 product rounding via svmul_f32_x + svadd_f32_x ==================\n";
    std::cout << std::scientific;

    // Base and neighbors around 1.0
    float one = 1.0f;
    float one_up = std::nextafterf(one, INFINITY);
    float one_dn = std::nextafterf(one, -INFINITY);
    uint32_t base_bits = f32_to_bits(one);
    print_fp32("one", one);
    print_fp32("one_up", one_up);
    print_fp32("one_dn", one_dn);
    std::cout << "ULP(1.0) = " << (one_up - one) << " ; base=0x" << std::hex << base_bits << std::dec << "\n";

    svbool_t pg = svptrue_b32();

    auto fma_equiv = [&](float a, float b){
        svfloat32_t acc = svdup_f32(0.0f);
        svfloat32_t av  = svdup_f32(a);
        svfloat32_t bv  = svdup_f32(b);
        svfloat32_t prod = svmul_f32_x(pg, av, bv);      // product rounding occurs here
        acc = svadd_f32_x(pg, acc, prod);                // accumulate result
        float out; svst1(pg, &out, acc);
        return out;
    };

    // Symmetric perturbations around 1.0: up/down by N ULPs
    for(int n : {1,2,4,8,16,32,64}){
        float b_up = one, b_dn = one;
        for(int i=0;i<n;++i){ b_up = std::nextafterf(b_up, INFINITY); }
        for(int i=0;i<n;++i){ b_dn = std::nextafterf(b_dn, -INFINITY); }

        float a = one;
        float prod_up = fma_equiv(a, b_up);
        float prod_dn = fma_equiv(a, b_dn);

        uint32_t pu_bits = f32_to_bits(prod_up);
        uint32_t pd_bits = f32_to_bits(prod_dn);

        std::cout << "---- n=" << n << " ULP steps around 1.0 ----\n";
        print_fp32("b_up", b_up);
        print_fp32("b_dn", b_dn);
        print_fp32("prod_up", prod_up);
        print_fp32("prod_dn", prod_dn);

        int ulps_up = int(pu_bits) - int(base_bits);
        int ulps_dn = int(pd_bits) - int(base_bits);
        std::cout << "ULP delta vs 1.0: prod_up=" << ulps_up << " prod_dn=" << ulps_dn << "\n";

        std::cout << "Nearest heuristic: "
                  << ((prod_up >= one && prod_dn <= one) ? "PASS (nearest behavior)" : "CHECK") << "\n";
        std::cout << "--------------------------------------------------------------------------------\n";
    }

    // Optional midpoint near 2.0 (not guaranteed exact tie but useful diagnostic)
    float two = 2.0f, two_up = std::nextafterf(two, INFINITY);
    float mid = two + 0.5f * (two_up - two);
    float prod_mid = fma_equiv(1.0f, mid);
    print_fp32("Result==> midpoint product near 2.0", prod_mid);

    return 0;
}

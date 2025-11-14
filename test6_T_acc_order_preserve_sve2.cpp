// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_acc_order_preserve_sve2.cpp -o test_T_acc_order_preserve_sve2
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

static svbfloat16_t load_bf16_vec_from_bits(const uint16_t bits[2]){
    alignas(64) __bf16 lanes[2];
    lanes[0] = bf16_from_bits(bits[0]);
    lanes[1] = bf16_from_bits(bits[1]);
    svbool_t pg = svwhilelt_b16((uint64_t)0, (uint64_t)2);
    return svld1_bf16(pg, lanes);
}

static float store_acc(svfloat32_t acc){
    float out;
    svbool_t pg = svwhilelt_b32((uint64_t)0, (uint64_t)1);
    svst1(pg, &out, acc);
    return out;
}

static void print_fp32(const char* tag, float v){
    uint32_t bits = f32_to_bits(v);
    std::cout << tag << " = " << std::setprecision(9) << std::scientific << v
              << " raw=" << std::bitset<32>(bits) << " : 0x" << std::hex << bits << std::dec << "\n";
}

int main(){
    std::cout << "=========================== FTTN: T_acc_order & T_pres_extra_acc (SVE2 BF16) ===========================\n";
    std::cout << std::scientific;

    // Canonical BF16 inputs
    uint16_t ONE_bits    = f32_to_bf16_bits(1.0f);                     // expected 0x3F80
    uint16_t EPS24_bits  = f32_to_bf16_bits(std::ldexp(1.0f, -24));    // ~0x3380
    uint16_t EPS25_bits  = f32_to_bf16_bits(std::ldexp(1.0f, -25));    // ~0x3300

    std::cout << "  ONE_bits  (bf16 0x" << std::hex << ONE_bits   << std::dec << ")\n";
    std::cout << "  EPS24_bits(bf16 0x" << std::hex << EPS24_bits << std::dec << ")\n";
    std::cout << "  EPS25_bits(bf16 0x" << std::hex << EPS25_bits << std::dec << ")\n";

    // Lanes
    uint16_t tiny_A_bits[2] = { EPS24_bits, EPS24_bits };
    uint16_t tiny_B_bits[2] = { ONE_bits,   ONE_bits   };

    uint16_t one_A_bits[2]  = { ONE_bits,   ONE_bits   };
    uint16_t one_B_bits[2]  = { ONE_bits,   ONE_bits   };

    // Print requested raw bits (first lane)
    std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(tiny_A_bits[0]) << " : 0x" << std::hex << tiny_A_bits[0] << std::dec << "\n";
    std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(tiny_B_bits[0]) << " : 0x" << std::hex << tiny_B_bits[0] << std::dec << "\n";

    // Load vectors
    svbfloat16_t tiny_A = load_bf16_vec_from_bits(tiny_A_bits);
    svbfloat16_t tiny_B = load_bf16_vec_from_bits(tiny_B_bits);
    svbfloat16_t one_A  = load_bf16_vec_from_bits(one_A_bits);
    svbfloat16_t one_B  = load_bf16_vec_from_bits(one_B_bits);

    // FP32 accumulator seed near 1.0
    float c1 = 1.0f;
    uint32_t c1_bits = f32_to_bits(c1);
    std::cout << "C1 init (FP32) : " << c1
              << " raw=" << std::bitset<32>(c1_bits) << " : 0x" << std::hex << c1_bits << std::dec << "\n";

    // Baseline near 1.0: tiny crumbs only (two EPS24)
    {
        svfloat32_t acc = svdup_f32(c1);
        acc = svbfdot_f32(acc, tiny_A, tiny_B); // adds EPS24*1 + EPS24*1
        float sum_c = store_acc(acc);
        print_fp32("Baseline sum_c", sum_c);

        // Neighbors around 1.0
        float base = 1.0f;
        float up   = std::nextafterf(base, INFINITY);
        uint32_t base_bits = f32_to_bits(base);
        uint32_t up_bits   = f32_to_bits(up);

        uint32_t sum_bits = f32_to_bits(sum_c);
        if(sum_bits == up_bits){
            std::cout << "Result==> Preservation: tiny crumbs raised result to 1.0 + 1 ULP (T_pres_extra_acc PASS).\n";
        } else if(sum_bits == base_bits){
            std::cout << "Result==> Collapse: tiny crumbs did not move final (no intermediate preservation).\n";
        } else {
            std::cout << "Result==> Non-canonical neighbor near 1.0; inspect bits.\n";
        }
    }

    // Order sensitivity near 1.0: add one large term only once, so total stays near 1.0
    // SeqA: tiny then large(= +1.0 contribution)
    // SeqB: large then tiny
    float hA, hB;
    {
        // Build a "single large" vec with only one lane contributing 1.0
        uint16_t large_once_A_bits[2] = { ONE_bits, 0x0000 };
        uint16_t large_once_B_bits[2] = { ONE_bits, 0x0000 };
        svbfloat16_t large_once_A = load_bf16_vec_from_bits(large_once_A_bits);
        svbfloat16_t large_once_B = load_bf16_vec_from_bits(large_once_B_bits);

        // SeqA
        svfloat32_t accA = svdup_f32(c1);
        accA = svbfdot_f32(accA, tiny_A,       tiny_B);      // tiny contributions
        accA = svbfdot_f32(accA, large_once_A, large_once_B);// add +1.0 once
        hA = store_acc(accA);
        print_fp32("SeqA (tiny -> +1 once) hA", hA);

        // SeqB
        svfloat32_t accB = svdup_f32(c1);
        accB = svbfdot_f32(accB, large_once_A, large_once_B);// +1.0 once
        accB = svbfdot_f32(accB, tiny_A,       tiny_B);      // tiny contributions
        hB = store_acc(accB);
        print_fp32("SeqB (+1 once -> tiny) hB", hB);

        uint32_t hA_bits = f32_to_bits(hA);
        uint32_t hB_bits = f32_to_bits(hB);
        bool order_changes = (hA_bits != hB_bits);

        float base = 1.0f + 1.0f; // expected center ~2.0 if +1 is added once to a 1.0 base
        // But tiny crumbs still keep us within a small neighborhood of that; classification by equality is sufficient for order test.
        if(order_changes){
            std::cout << "Result==> Case2 (near 2.0 total): Order-sensitive; path normalization/rounding differs.\n";
        } else {
            std::cout << "Result==> Case1/3 (near 2.0 total): Order-independent.\n";
        }
    }

    // Large+tiny toward 3.0: classify around 3.0 (fixing your earlier mismatch)
    float h1, h2;
    {
        float c3 = 1.0f;
        uint32_t c3_bits = f32_to_bits(c3);
        std::cout << "C3 init (FP32) : " << c3
                  << " raw=" << std::bitset<32>(c3_bits) << " : 0x" << std::hex << c3_bits << std::dec << "\n";

        // Seq1: tiny then large-large (two lanes of 1.0×1.0)
        svfloat32_t acc1 = svdup_f32(c3);
        acc1 = svbfdot_f32(acc1, tiny_A, tiny_B); // +2*EPS24
        acc1 = svbfdot_f32(acc1, one_A,  one_B ); // +2*1.0
        h1 = store_acc(acc1);
        print_fp32("Seq1 (tiny -> large+large) h1", h1);

        // Seq2: large-large then tiny
        svfloat32_t acc2 = svdup_f32(c3);
        acc2 = svbfdot_f32(acc2, one_A,  one_B ); // +2*1.0
        acc2 = svbfdot_f32(acc2, tiny_A, tiny_B); // +2*EPS24
        h2 = store_acc(acc2);
        print_fp32("Seq2 (large+large -> tiny) h2", h2);

        // Classify around 3.0
        float base3 = 3.0f;
        float up3   = std::nextafterf(base3, INFINITY);
        float down3 = std::nextafterf(base3, -INFINITY);
        uint32_t h1_bits = f32_to_bits(h1), h2_bits = f32_to_bits(h2);
        uint32_t base3_bits = f32_to_bits(base3);
        uint32_t up3_bits   = f32_to_bits(up3);
        uint32_t down3_bits = f32_to_bits(down3);
        std::cout << "Neighbors around 3.0: base3=0x" << std::hex << base3_bits
                  << " up3=0x" << up3_bits << " down3=0x" << down3_bits << std::dec << "\n";
    std::cout << "==========================================================\n";

        bool order_changes = (h1_bits != h2_bits);
        if(order_changes){
            std::cout << "Case2 (around 3.0): Order-sensitive.\n";
        } else {
            if(h1_bits == up3_bits){
                std::cout << "Result==> Order-independent and tiny preserved (rounded up neighbor at 3.0).\n";
            } else if(h1_bits == base3_bits || h1_bits == down3_bits){
                std::cout << "Result==> Order-independent; inspect whether tiny preserved or collapsed near 3.0.\n";
            } else {
                std::cout << "Result==> Non-canonical neighbor around 3.0; inspect bits.\n";
            }
        }
    }
    std::cout << "==========================================================\n";

    return 0;
}

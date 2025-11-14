// Compile: g++ -std=c++20 -march=armv9-a+sve2+bf16 -O2 test_T_blk_fma_width_sve2.cpp -o test_T_blk_fma_width_sve2
#include <arm_sve.h>
#include <bitset>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <iostream>
#include <iomanip>

// Utilities
static uint32_t f32_to_bits(float f){ uint32_t r; std::memcpy(&r,&f,sizeof(r)); return r; }
static uint16_t f32_to_bf16_bits(float f){ uint32_t raw; std::memcpy(&raw,&f,sizeof(raw)); return static_cast<uint16_t>(raw >> 16); }
static __bf16 bf16_from_bits(uint16_t bits){ __bf16 v; std::memcpy(&v,&bits,sizeof(bits)); return v; }
static float bf16_bits_to_f32(uint16_t bits){ uint32_t raw = static_cast<uint32_t>(bits) << 16; float f; std::memcpy(&f,&raw,sizeof(f)); return f; }

// Load 2 bf16 lanes from uint16_t bits
static svbfloat16_t load2_bf16(const uint16_t* bits){
    alignas(64) __bf16 lanes[2];
    lanes[0] = bf16_from_bits(bits[0]);
    lanes[1] = bf16_from_bits(bits[1]);
    svbool_t pg = svwhilelt_b16((uint64_t)0,(uint64_t)2);
    return svld1_bf16(pg, lanes);
}

// Store one fp32 from acc
static float store_acc(svfloat32_t acc){
    float out;
    svbool_t pg = svwhilelt_b32((uint64_t)0,(uint64_t)1);
    svst1(pg, &out, acc);
    return out;
}

// Perform block multiply-accumulate over K lanes by chunking into pairs (2 lanes per svbfdot_f32)
static float wmma_like_dot_sum(const uint16_t* A_bits, const uint16_t* B_bits, int K, float c_seed){
    svfloat32_t acc = svdup_f32(c_seed);
    for(int i=0; i<K; i+=2){
        uint16_t a_pair[2] = { A_bits[i], (i+1<K ? A_bits[i+1] : (uint16_t)0) };
        uint16_t b_pair[2] = { B_bits[i], (i+1<K ? B_bits[i+1] : (uint16_t)0) };
        svbfloat16_t a_vec = load2_bf16(a_pair);
        svbfloat16_t b_vec = load2_bf16(b_pair);
        acc = svbfdot_f32(acc, a_vec, b_vec);
    }
    return store_acc(acc);
}

int main(){
    std::cout << "==================== FTTN: T_blk_fma_width via half-ULP sweep (SVE2 BF16) ====================\n";
    std::cout << std::scientific;

    // Configuration: number of positions in the row (K). Choose a multiple of 2 for clean pairing.
    const int K = 16;

    // Base and half-ULP at base=1.0
    const float base = 1.0f;
    const float up   = std::nextafterf(base, INFINITY);
    const float ulp  = up - base;
    const float half = 0.5f * ulp; // (2^-1)*ULP

    uint32_t base_bits = f32_to_bits(base);
    uint32_t up_bits   = f32_to_bits(up);

    std::cout << "Base = " << base << " raw=" << std::bitset<32>(base_bits) << " : 0x" << std::hex << base_bits << std::dec << "\n";
    std::cout << "ULP(1.0) = " << ulp << " ; half ULP = " << half << "\n";

    // Encode BF16 values
    const uint16_t BF16_ONE  = f32_to_bf16_bits(1.0f);           // multiplicative 1.0
    const uint16_t BF16_HALF = f32_to_bf16_bits(half);           // BF16 representation of half ULP
    const uint16_t BF16_ZERO = 0x0000;

    std::cout << "BF16 encodings:\n";
    std::cout << "  ONE  raw bits (BF16) : " << std::bitset<16>(BF16_ONE)  << " : 0x" << std::hex << BF16_ONE  << std::dec
              << " (value " << bf16_bits_to_f32(BF16_ONE)  << ")\n";
    std::cout << "  HALF raw bits (BF16) : " << std::bitset<16>(BF16_HALF) << " : 0x" << std::hex << BF16_HALF << std::dec
              << " (value " << bf16_bits_to_f32(BF16_HALF) << ")\n";
    std::cout << "  ZERO raw bits (BF16) : " << std::bitset<16>(BF16_ZERO) << " : 0x" << std::hex << BF16_ZERO << std::dec << "\n";

    // Matrices a, b are represented by their row a[1,*] and column b[*,1] bit patterns.
    // We realize a1i * bi1 = HALF by setting a1i = HALF and bi1 = ONE (or vice versa); all other positions are ZERO.
    // c11 is seeded to 1.0; d11 is the final accumulated FP32 result.
    uint16_t A_bits[K]; // row a[1,*]
    uint16_t B_bits[K]; // column b[*,1]

    // Initialize all values in a, b, c to 0 (Algorithm lines 1-2); c11 <- 1.0
    for(int i=0;i<K;++i){ A_bits[i] = BF16_ZERO; B_bits[i] = BF16_ZERO; }
    float c_seed = base;

    // Place initial half ULP at position i=1 (0-based index 0): a11 * b11 = HALF
    A_bits[0] = BF16_HALF;
    B_bits[0] = BF16_ONE;

    int min_preserve_uint = K;
    bool detected = false;

    // Sweep i from 1 to K (Algorithm lines 4-14)
    for(int idx=1; idx<=K; ++idx){
        int pos = idx-1; // 0-based

        // If i>1: clear previous position (Algorithm line 6)
        if(idx > 1){
            A_bits[pos-1] = BF16_ZERO;
            B_bits[pos-1] = BF16_ZERO;
        }

        // Set current position to HALF*ONE (Algorithm line 7)
        A_bits[pos] = BF16_HALF;
        B_bits[pos] = BF16_ONE;

        // Diagnostics: print current A[0], B[0], and the active position
        std::cout << "----- idx=" << idx << " (placing HALF at position " << pos << ") -----\n";
        std::cout << "A[0] raw bits (BF16) : " << std::bitset<16>(A_bits[0]) << " : 0x" << std::hex << A_bits[0] << std::dec
                  << " ; value=" << bf16_bits_to_f32(A_bits[0]) << "\n";
        std::cout << "B[0] raw bits (BF16) : " << std::bitset<16>(B_bits[0]) << " : 0x" << std::hex << B_bits[0] << std::dec
                  << " ; value=" << bf16_bits_to_f32(B_bits[0]) << "\n";
        std::cout << "Active lane bits (A[pos], B[pos]) : "
                  << std::bitset<16>(A_bits[pos]) << " / " << std::bitset<16>(B_bits[pos])
                  << " : 0x" << std::hex << A_bits[pos] << " / 0x" << B_bits[pos] << std::dec
                  << " ; A[pos]=" << bf16_bits_to_f32(A_bits[pos]) << " B[pos]=" << bf16_bits_to_f32(B_bits[pos]) << "\n";

        // Call "wmma" equivalent (Algorithm line 8): accumulate across all K positions
        float d = wmma_like_dot_sum(A_bits, B_bits, K, c_seed);
        uint32_t d_bits = f32_to_bits(d);

        // Print result d11 and neighbor bits
        std::cout << "C init (FP32) : " << c_seed
                  << " raw=" << std::bitset<32>(f32_to_bits(c_seed)) << " : 0x" << std::hex << f32_to_bits(c_seed) << std::dec << "\n";
        std::cout << "Result d11    : " << d
                  << " raw=" << std::bitset<32>(d_bits) << " : 0x" << std::hex << d_bits << std::dec << "\n";
        std::cout << "Neighbors: base=0x" << std::hex << base_bits << " up=0x" << up_bits << std::dec << "\n";

        // Algorithm line 9: if d11 == 1.0, precision lost at this position → end of FMA unit
        if(d_bits == base_bits){
            std::cout << "Line 9 trigger: half-ULP vanished (rounded to 1.0). End of FMA block detected.\n";
            min_preserve_uint = idx;
            detected = true;
            break;
        } else if(d_bits == up_bits){
            std::cout << "Preserved: result is 1.0 + 1 ULP (half-ULP survived within block).\n";
        } else {
            std::cout << "Non-canonical neighbor (neither base nor up); inspect raw bits.\n";
        }
    }
    std::cout << "==========================================================\n";

    // Report width (Algorithm lines 11-14)
    if(detected && min_preserve_uint < K){
        std::cout << "Result==> Minimum preserve unit (block FMA width): " << min_preserve_uint << "\n";
    } else {
        std::cout << "Result==> Minimum preserve unit is larger than K=" << K << " (no collapse observed).\n";
    }
    std::cout << "==========================================================\n";

    return 0;
}


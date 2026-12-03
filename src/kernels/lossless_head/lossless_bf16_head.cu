#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
// Match the four-BF16 lane loads, FMA order and FP32 reduction tree used by
// Qwen4Exp's SM121 skinny head. The source weight encoding alone changes.
template <int Rows, int BlockSize>
__global__ void
project_rows(const __nv_bfloat16 *__restrict__ x, const uint8_t *__restrict__ sign_mantissa,
             const uint8_t *__restrict__ exponent_offsets, const uint32_t *__restrict__ group_tags,
             const uint8_t *__restrict__ exception_exponents, __nv_bfloat16 *out, int count) {
    const int thread = threadIdx.x, lane = thread & 31, vocab_row = blockIdx.x;
    float sums[Rows] = {};
#pragma unroll
    for (int tile = 0; tile < 2560 / (4 * BlockSize); ++tile) {
        const int k = (tile * BlockSize + thread) * 4;
        uint2 pair;
        {
            const unsigned tag = group_tags[vocab_row * 40 + k / 64];
            const unsigned sign_bits =
                *reinterpret_cast<const uint32_t *>(sign_mantissa + vocab_row * 2560 + k);
            unsigned exponents;
            // A normal tag contains the smallest of 64 exponents. Larger tags
            // index the full 64-byte exponent vector for an exceptional group.
            if (tag < 256) {
                const unsigned deltas = *reinterpret_cast<const uint16_t *>(
                    exponent_offsets + vocab_row * 1280 + k / 2);
                exponents = tag * 0x01010101u + (deltas & 15u) + ((deltas & 240u) << 4) +
                            ((deltas & 3840u) << 8) + ((deltas & 61440u) << 12);
            } else
                exponents = *reinterpret_cast<const uint32_t *>(exception_exponents +
                                                                (tag - 256) * 64 + (k % 64));
            // Reconstruct each BF16 sign, 8-bit exponent and 7-bit mantissa.
            const unsigned v0 =
                (sign_bits & 127u) | ((sign_bits & 128u) << 8) | ((exponents & 255u) << 7);
            const unsigned v1 =
                ((sign_bits >> 8) & 127u) | (sign_bits & 32768u) | (((exponents >> 8) & 255u) << 7);
            const unsigned v2 = ((sign_bits >> 16) & 127u) | ((sign_bits >> 8) & 32768u) |
                                (((exponents >> 16) & 255u) << 7);
            const unsigned v3 = ((sign_bits >> 24) & 127u) | ((sign_bits >> 16) & 32768u) |
                                ((exponents >> 24) << 7);
            pair = make_uint2(v0 | (v1 << 16), v2 | (v3 << 16));
        }
        const float weights[] = {
            __uint_as_float(pair.x << 16), __uint_as_float(pair.x & 0xffff0000u),
            __uint_as_float(pair.y << 16), __uint_as_float(pair.y & 0xffff0000u)};
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const uint2 activation = *reinterpret_cast<const uint2 *>(x + i * 2560 + k);
            sums[i] = fmaf(__uint_as_float(activation.x << 16), weights[0], sums[i]);
            sums[i] = fmaf(__uint_as_float(activation.x & 0xffff0000u), weights[1], sums[i]);
            sums[i] = fmaf(__uint_as_float(activation.y << 16), weights[2], sums[i]);
            sums[i] = fmaf(__uint_as_float(activation.y & 0xffff0000u), weights[3], sums[i]);
        }
    }
    __shared__ float warp_sums[Rows][BlockSize / 32];
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
#pragma unroll
        for (int bit = 16; bit > 0; bit >>= 1)
            sums[i] += __shfl_xor_sync(0xffffffffu, sums[i], bit);
        if (lane == 0)
            warp_sums[i][thread / 32] = sums[i];
    }
    __syncthreads();
    if (thread < Rows) {
        float result = warp_sums[thread][0];
#pragma unroll
        for (int j = 1; j < BlockSize / 32; ++j)
            result += warp_sums[thread][j];
        out[thread * count + vocab_row] = __float2bfloat16_rn(result);
    }
}

extern "C" __declspec(dllexport) int rtx_lossless_head_abi() { return 1; }

extern "C" __declspec(dllexport) int
rtx_lossless_head_bf16(const __nv_bfloat16 *x, const uint8_t *sign_mantissa,
                       const uint8_t *exponent_offsets, const uint32_t *group_tags,
                       const uint8_t *exception_exponents, __nv_bfloat16 *y, int rows, int count,
                       void *stream) {
    if ((rows != 2 && rows != 4 && rows != 8) || count != 248320 || !x || !sign_mantissa ||
        !exponent_offsets || !group_tags || !exception_exponents || !y)
        return -1;
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(sign_mantissa) |
         reinterpret_cast<uintptr_t>(exponent_offsets) | reinterpret_cast<uintptr_t>(group_tags) |
         reinterpret_cast<uintptr_t>(exception_exponents) | reinterpret_cast<uintptr_t>(y)) %
            16 !=
        0)
        return -2;
    const auto active = static_cast<cudaStream_t>(stream);
    switch (rows) {
    case 2:
        project_rows<2, 128><<<count, 128, 0, active>>>(x, sign_mantissa, exponent_offsets,
                                                        group_tags, exception_exponents, y, count);
        break;
    case 4:
        project_rows<4, 32><<<count, 32, 0, active>>>(x, sign_mantissa, exponent_offsets,
                                                      group_tags, exception_exponents, y, count);
        break;
    case 8:
        project_rows<8, 64><<<count, 64, 0, active>>>(x, sign_mantissa, exponent_offsets,
                                                      group_tags, exception_exponents, y, count);
        break;
    }
    return static_cast<int>(cudaGetLastError());
}

// A block owns one 32-token grammar word across all verification rows.
// Use the same FMA and warp reductions as project_rows for the retained logits.
template <int Rows, int Threads>
__global__ void project_masked(const __nv_bfloat16 *x, const __nv_bfloat16 *weight,
                               const uint32_t *masks, __nv_bfloat16 *out, int vocab) {
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int first = blockIdx.x * 32;
    __shared__ uint32_t admitted;
    __shared__ float partial[Rows][Threads / 32];
    if (thread < 32) {
        bool present = false;
        for (int row = 0; row < Rows; ++row) {
            present |= (masks[row * (vocab / 32) + blockIdx.x] >> thread) & 1u;
            out[row * vocab + first + thread] = __float2bfloat16_rn(-CUDART_INF_F);
        }
        const auto bits = __ballot_sync(0xffffffffu, present);
        if (thread == 0) admitted = bits;
    }
    __syncthreads();
    for (uint32_t bits = admitted; bits; bits &= bits - 1) {
        const int token = first + __ffs(bits) - 1;
        float sums[Rows] = {};
        for (int tile = 0; tile < 2560 / (4 * Threads); ++tile) {
            const int k = 4 * (tile * Threads + thread);
            const uint2 w = *reinterpret_cast<const uint2 *>(weight + token * 2560 + k);
            for (int row = 0; row < Rows; ++row) {
                const uint2 a = *reinterpret_cast<const uint2 *>(x + row * 2560 + k);
                sums[row] = fmaf(__uint_as_float(a.x << 16), __uint_as_float(w.x << 16), sums[row]);
                sums[row] = fmaf(__uint_as_float(a.x & 0xffff0000u), __uint_as_float(w.x & 0xffff0000u), sums[row]);
                sums[row] = fmaf(__uint_as_float(a.y << 16), __uint_as_float(w.y << 16), sums[row]);
                sums[row] = fmaf(__uint_as_float(a.y & 0xffff0000u), __uint_as_float(w.y & 0xffff0000u), sums[row]);
            }
        }
        for (int row = 0; row < Rows; ++row) {
            for (int bit = 16; bit; bit >>= 1)
                sums[row] += __shfl_xor_sync(0xffffffffu, sums[row], bit);
            if (lane == 0) partial[row][thread / 32] = sums[row];
        }
        __syncthreads();
        if (thread < Rows && ((masks[thread * (vocab / 32) + blockIdx.x] >> (token % 32)) & 1u)) {
            float result = partial[thread][0];
            for (int warp = 1; warp < Threads / 32; ++warp) result += partial[thread][warp];
            out[thread * vocab + token] = __float2bfloat16_rn(result);
        }
        __syncthreads();
    }
}

extern "C" __declspec(dllexport) int rtx_lossless_head_masked(const __nv_bfloat16 *x,
        const __nv_bfloat16 *weight, const uint32_t *mask, __nv_bfloat16 *out,
        int rows, int vocab, void *stream) {
    if (!x || !weight || !mask || !out || vocab != 248320) return -1;
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight) |
         reinterpret_cast<uintptr_t>(out)) % 16 || reinterpret_cast<uintptr_t>(mask) % 4) return -2;
    const auto active = static_cast<cudaStream_t>(stream);
    const int grid = vocab / 32;
    switch (rows) {
    case 2: project_masked<2, 128><<<grid, 128, 0, active>>>(x, weight, mask, out, vocab); break;
    case 4: project_masked<4, 32><<<grid, 32, 0, active>>>(x, weight, mask, out, vocab); break;
    case 8: project_masked<8, 64><<<grid, 64, 0, active>>>(x, weight, mask, out, vocab); break;
    default: return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

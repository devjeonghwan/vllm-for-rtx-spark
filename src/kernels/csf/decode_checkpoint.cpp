#include <arm64_neon.h>
#include <cstdint>
#include <cstring>

// Original codec-0 records hold 16 row bases followed by paired low/high nibbles.
extern "C" __declspec(dllexport) int rtx_csf_decode_scale(
    const uint8_t* fixed, uint64_t fixed_size, const uint8_t* exceptions,
    uint64_t exception_size, uint32_t rows, uint32_t columns, uint8_t* output,
    uint64_t output_size) noexcept {
    const uint64_t total = uint64_t(rows) * columns;
    if (!fixed || !output || (exception_size && !exceptions) || (exception_size % 4)
        || !rows || rows % 16 || !columns || columns % 2 || total > (1u << 24)
        || output_size != total || fixed_size != uint64_t(rows) * (1 + columns / 2)) {
        return 1;
    }
    uint8_t* const plane = output;
    const uint32_t pairs = columns / 2;
    for (uint32_t row = 0; row < rows; row += 16) {
        const uint8_t* bases = fixed;
        const uint8_t* packed = fixed + 16;
        for (uint32_t i = 0; i < 16; ++i) {
            const uint8_t base = bases[i];
            if (base > 240) return 2;
            const uint8x16_t base16 = vdupq_n_u8(base);
            uint32_t j = 0;
            for (; j + 16 <= pairs; j += 16) {
                const uint8x16_t p = vld1q_u8(packed + j);
                const uint8x16_t low = vandq_u8(p, vdupq_n_u8(15));
                const uint8x16_t high = vshrq_n_u8(p, 4);
                const uint8x16x2_t decoded = {vaddq_u8(base16, low), vaddq_u8(base16, high)};
                vst2q_u8(output + 2 * j, decoded);
            }
            for (; j < pairs; ++j) {
                const uint8_t p = packed[j];
                output[2 * j] = base + (p & 15);
                output[2 * j + 1] = base + (p >> 4);
            }
            output += columns;
            packed += pairs;
        }
        fixed = packed;
    }
    uint32_t previous = 0;
    for (uint64_t offset = 0; offset < exception_size; offset += 4) {
        uint32_t word;
        std::memcpy(&word, exceptions + offset, sizeof(word));
        const uint32_t pos = word & 0xffffff;
        if (pos >= total || (offset && pos <= previous)) return 3;
        plane[pos] = uint8_t(word >> 24);
        previous = pos;
    }
    return 0;
}

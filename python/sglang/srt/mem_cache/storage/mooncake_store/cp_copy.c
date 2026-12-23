#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>


__attribute__((target("avx2")))
static void stream_avx2(void *destination, const void *source, size_t length)
{
    char *out = destination;
    const char *in = source;
    for (size_t offset = 0; offset < length; offset += 128) {
        _mm256_stream_si256((__m256i *)(out + offset), _mm256_load_si256((const __m256i *)(in + offset)));
        _mm256_stream_si256((__m256i *)(out + offset + 32), _mm256_load_si256((const __m256i *)(in + offset + 32)));
        _mm256_stream_si256((__m256i *)(out + offset + 64), _mm256_load_si256((const __m256i *)(in + offset + 64)));
        _mm256_stream_si256((__m256i *)(out + offset + 96), _mm256_load_si256((const __m256i *)(in + offset + 96)));
    }
    _mm_sfence();
}


// Return whether this copy actually used streaming stores.
int copy_l2_page(void *dst, const void *src, size_t length)
{
    if (length >= 64 * 1024 && length % 256 == 0 &&
        (((uintptr_t)dst | (uintptr_t)src) % 64) == 0 &&
        __builtin_cpu_supports("avx2")) {
        stream_avx2(dst, src, length);
        return 1;
    }
    memcpy(dst, src, length);
    return 0;
}

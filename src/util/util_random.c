#include "util/util_random.h"

#include <math.h>
#include <stdlib.h>

#define URN_DEFAULT_SEED 0x9E3779B97F4A7C15ULL
#define URN_PI 3.14159265358979323846f

struct UtilRandom {
    uint64_t p_state;
};

UtilRandom *urn_create(uint64_t seed)
{
    UtilRandom *handle = calloc(1, sizeof(UtilRandom));
    if (handle == NULL) {
        return NULL;
    }
    handle->p_state = seed != 0 ? seed : URN_DEFAULT_SEED;
    return handle;
}

void urn_destroy(UtilRandom *handle)
{
    free(handle);
}

uint32_t urn_next_u32(UtilRandom *handle)
{
    handle->p_state ^= handle->p_state >> 12;
    handle->p_state ^= handle->p_state << 25;
    handle->p_state ^= handle->p_state >> 27;
    return (uint32_t)((handle->p_state * 0x2545F4914F6CDD1DULL) >> 32);
}

float urn_next_float(UtilRandom *handle)
{
    return (float)(urn_next_u32(handle) >> 8) / 16777216.0f;
}

float urn_next_gaussian(UtilRandom *handle)
{
    float first = urn_next_float(handle);
    float second = urn_next_float(handle);
    if (first < 1e-7f) {
        first = 1e-7f;
    }
    return sqrtf(-2.0f * logf(first)) * cosf(2.0f * URN_PI * second);
}

int urn_next_int(UtilRandom *handle, int upper_bound)
{
    if (upper_bound <= 0) {
        return 0;
    }
    return (int)(urn_next_u32(handle) % (uint32_t)upper_bound);
}

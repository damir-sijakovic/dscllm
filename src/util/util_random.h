#ifndef UTIL_UTIL_RANDOM_H
#define UTIL_UTIL_RANDOM_H

#include <stdint.h>

// Small deterministic pseudo random generator (xorshift64*).
typedef struct UtilRandom UtilRandom;

UtilRandom *urn_create(uint64_t seed);
void urn_destroy(UtilRandom *handle);

uint32_t urn_next_u32(UtilRandom *handle);

// Uniform float in [0, 1).
float urn_next_float(UtilRandom *handle);

// Normal distribution, mean 0, standard deviation 1.
float urn_next_gaussian(UtilRandom *handle);

// Uniform integer in [0, upper_bound). Returns 0 when upper_bound <= 0.
int urn_next_int(UtilRandom *handle, int upper_bound);

#endif // UTIL_UTIL_RANDOM_H

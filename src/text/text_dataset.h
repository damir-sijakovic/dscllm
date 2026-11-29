#ifndef TEXT_TEXT_DATASET_H
#define TEXT_TEXT_DATASET_H

#include <stdbool.h>
#include <stddef.h>

#include "util/util_random.h"

// Token stream split into a training part and a validation part, served as
// random (input, target) batches where target is input shifted by one.
typedef struct TextDataset TextDataset;

typedef enum {
    TSP_TRAIN = 0,
    TSP_VALIDATION,
    TSP_END
} TextDatasetSplitType;

typedef enum {
    TDE_NONE = 0,
    TDE_OUT_OF_MEMORY,
    TDE_INVALID_ARGUMENT,
    TDE_TOO_SMALL,
    TDE_END
} TextDatasetErrorType;

typedef struct {
    TextDatasetErrorType error_code;
    char error_message[256];
} TextDatasetErrorMessage;

TextDataset *tds_create(void);
void tds_destroy(TextDataset *handle);

// Copies tokens. The last validation_fraction of them is the validation split.
bool tds_set_tokens(TextDataset *handle, const int *tokens, size_t token_count, float validation_fraction);

// Fills inputs and targets, each batch_size * seq_length tokens.
bool tds_next_batch(TextDataset *handle, UtilRandom *random, TextDatasetSplitType split,
                    int batch_size, int seq_length, int *inputs, int *targets);

const TextDatasetErrorMessage *tds_get_error(const TextDataset *handle);
TextDatasetErrorType tds_get_error_code(const TextDataset *handle);
void tds_set_error(TextDataset *handle, TextDatasetErrorType code, const char *message);

#endif // TEXT_TEXT_DATASET_H

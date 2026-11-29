#include "text/text_dataset.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct TextDataset {
    int *p_tokens;
    size_t p_token_count;
    size_t p_train_count;
    TextDatasetErrorMessage p_error;
};

TextDataset *tds_create(void)
{
    return calloc(1, sizeof(TextDataset));
}

void tds_destroy(TextDataset *handle)
{
    if (handle == NULL) {
        return;
    }
    free(handle->p_tokens);
    free(handle);
}

bool tds_set_tokens(TextDataset *handle, const int *tokens, size_t token_count, float validation_fraction)
{
    if (tokens == NULL || token_count == 0 || validation_fraction < 0.0f || validation_fraction >= 1.0f) {
        tds_set_error(handle, TDE_INVALID_ARGUMENT, "invalid tokens or validation fraction");
        return false;
    }

    int *copy = malloc(token_count * sizeof(int));
    if (copy == NULL) {
        tds_set_error(handle, TDE_OUT_OF_MEMORY, "out of memory copying tokens");
        return false;
    }
    memcpy(copy, tokens, token_count * sizeof(int));

    free(handle->p_tokens);
    handle->p_tokens = copy;
    handle->p_token_count = token_count;
    handle->p_train_count = (size_t)((double)token_count * (1.0 - validation_fraction));
    tds_set_error(handle, TDE_NONE, "");
    return true;
}

bool tds_next_batch(TextDataset *handle, UtilRandom *random, TextDatasetSplitType split,
                    int batch_size, int seq_length, int *inputs, int *targets)
{
    if (batch_size <= 0 || seq_length <= 0 || split < 0 || split >= TSP_END) {
        tds_set_error(handle, TDE_INVALID_ARGUMENT, "invalid batch arguments");
        return false;
    }

    size_t start = split == TSP_TRAIN ? 0 : handle->p_train_count;
    size_t end = split == TSP_TRAIN ? handle->p_train_count : handle->p_token_count;
    size_t span = end - start;
    if (span < (size_t)seq_length + 1) {
        char message[256];
        snprintf(message, sizeof(message), "%s split has %zu tokens, need at least %d",
                 split == TSP_TRAIN ? "train" : "validation", span, seq_length + 1);
        tds_set_error(handle, TDE_TOO_SMALL, message);
        return false;
    }

    for (int b = 0; b < batch_size; b++) {
        size_t offset = start + (size_t)urn_next_int(random, (int)(span - (size_t)seq_length));
        memcpy(inputs + (size_t)b * seq_length, handle->p_tokens + offset, (size_t)seq_length * sizeof(int));
        memcpy(targets + (size_t)b * seq_length, handle->p_tokens + offset + 1, (size_t)seq_length * sizeof(int));
    }
    return true;
}

const TextDatasetErrorMessage *tds_get_error(const TextDataset *handle)
{
    return &handle->p_error;
}

TextDatasetErrorType tds_get_error_code(const TextDataset *handle)
{
    return handle->p_error.error_code;
}

void tds_set_error(TextDataset *handle, TextDatasetErrorType code, const char *message)
{
    handle->p_error.error_code = code;
    snprintf(handle->p_error.error_message, sizeof(handle->p_error.error_message), "%s", message);
}

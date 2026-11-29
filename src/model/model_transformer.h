#ifndef MODEL_MODEL_TRANSFORMER_H
#define MODEL_MODEL_TRANSFORMER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#include "util/util_random.h"

// Tiny GPT style decoder-only transformer with hand written forward and
// backward passes and an AdamW optimizer.
typedef struct ModelTransformer ModelTransformer;

// Plain value type, like the error message struct: callers fill it in.
typedef struct {
    int vocab_size;
    int context_length;
    int embedding_size;
    int layer_count;
    int head_count;
} ModelTransformerConfiguration;

typedef enum {
    MTE_NONE = 0,
    MTE_OUT_OF_MEMORY,
    MTE_INVALID_ARGUMENT,
    MTE_INVALID_STATE,
    MTE_IO,
    MTE_BAD_FORMAT,
    MTE_END
} ModelTransformerErrorType;

typedef struct {
    ModelTransformerErrorType error_code;
    char error_message[256];
} ModelTransformerErrorMessage;

// Returns NULL on invalid configuration or out of memory.
ModelTransformer *mtr_create(const ModelTransformerConfiguration *configuration);
void mtr_destroy(ModelTransformer *handle);

void mtr_init_weights(ModelTransformer *handle, UtilRandom *random);

const ModelTransformerConfiguration *mtr_get_configuration(const ModelTransformer *handle);
size_t mtr_get_parameter_count(const ModelTransformer *handle);

// inputs and targets are batch_size * seq_length tokens. targets may be NULL
// (inference only). The first call fixes the maximum batch size.
bool mtr_forward(ModelTransformer *handle, const int *inputs, const int *targets,
                 int batch_size, int seq_length);

// Mean cross entropy loss of the last forward pass, or -1 without targets.
float mtr_get_loss(const ModelTransformer *handle);

void mtr_zero_grad(ModelTransformer *handle);

// Accumulates gradients of the last forward pass (which needs targets).
bool mtr_backward(ModelTransformer *handle);

// Scales gradients so their global norm is at most max_norm.
// Returns the norm before clipping.
float mtr_clip_gradients(ModelTransformer *handle, float max_norm);

// One AdamW step.
bool mtr_update(ModelTransformer *handle, float learning_rate, float beta1, float beta2,
                float epsilon, float weight_decay);

// Scores every possible next token after tokens. Returns vocab_size logits
// (higher = more likely), owned by the handle and valid until the next
// mtr_predict / mtr_sample call. Returns NULL on error.
// Uses a key / value cache: positions that match the previous call are not
// recomputed, so appending or editing near the end is cheap. Past
// context_length tokens the window jumps forward, keeping the newest half.
const float *mtr_predict(ModelTransformer *handle, const int *tokens, int token_count);

// Predicts the token after tokens with mtr_predict and picks one.
// temperature <= 0 picks the most likely token. Returns -1 on error.
int mtr_sample(ModelTransformer *handle, UtilRandom *random, const int *tokens, int token_count,
               float temperature);

// Checkpoint: configuration followed by the parameters.
bool mtr_write(ModelTransformer *handle, FILE *file);
bool mtr_read_configuration(FILE *file, ModelTransformerConfiguration *configuration);
bool mtr_read_parameters(ModelTransformer *handle, FILE *file);

const ModelTransformerErrorMessage *mtr_get_error(const ModelTransformer *handle);
ModelTransformerErrorType mtr_get_error_code(const ModelTransformer *handle);
void mtr_set_error(ModelTransformer *handle, ModelTransformerErrorType code, const char *message);

#endif // MODEL_MODEL_TRANSFORMER_H

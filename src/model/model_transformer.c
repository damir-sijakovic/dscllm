#include "model/model_transformer.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MTR_PARAMETER_TENSOR_COUNT 16
#define MTR_ACTIVATION_TENSOR_COUNT 23
#define MTR_FILE_MAGIC 0x4D4C4C54 // "TLLM"
#define MTR_FILE_VERSION 1
#define MTR_LAYER_NORM_EPSILON 1e-5f
#define MTR_INIT_STANDARD_DEVIATION 0.02f
#define MTR_GELU_SCALE 0.7978845608028654f // sqrt(2 / pi)

// Loops smaller than this (in multiply-adds) stay on one thread, where thread
// start-up would cost more than it saves (e.g. generating one token).
#define MTR_PARALLEL_THRESHOLD 32768

// Shapes use: V vocab, T context, C channels, L layers, H heads, B batch.
typedef struct {
    float *p_token_embedding;              // V x C (also the output head)
    float *p_position_embedding;           // T x C
    float *p_norm1_weight;                 // L x C
    float *p_norm1_bias;                   // L x C
    float *p_qkv_weight;                   // L x 3C x C
    float *p_qkv_bias;                     // L x 3C
    float *p_attention_projection_weight;  // L x C x C
    float *p_attention_projection_bias;    // L x C
    float *p_norm2_weight;                 // L x C
    float *p_norm2_bias;                   // L x C
    float *p_mlp_up_weight;                // L x 4C x C
    float *p_mlp_up_bias;                  // L x 4C
    float *p_mlp_down_weight;              // L x C x 4C
    float *p_mlp_down_bias;                // L x C
    float *p_final_norm_weight;            // C
    float *p_final_norm_bias;              // C
} ModelTransformerParameters;

typedef struct {
    float *p_encoded;                // B x T x C
    float *p_norm1;                  // L x B x T x C
    float *p_norm1_mean;             // L x B x T
    float *p_norm1_inverse_std;      // L x B x T
    float *p_qkv;                    // L x B x T x 3C
    float *p_attention_output;       // L x B x T x C
    float *p_attention_scores;       // L x B x H x T x T (before softmax)
    float *p_attention_weights;      // L x B x H x T x T (after softmax)
    float *p_attention_projection;   // L x B x T x C
    float *p_residual2;              // L x B x T x C
    float *p_norm2;                  // L x B x T x C
    float *p_norm2_mean;             // L x B x T
    float *p_norm2_inverse_std;      // L x B x T
    float *p_mlp_hidden;             // L x B x T x 4C
    float *p_mlp_activated;          // L x B x T x 4C
    float *p_mlp_output;             // L x B x T x C
    float *p_residual3;              // L x B x T x C
    float *p_final_norm;             // B x T x C
    float *p_final_norm_mean;        // B x T
    float *p_final_norm_inverse_std; // B x T
    float *p_logits;                 // B x T x V
    float *p_probabilities;          // B x T x V
    float *p_losses;                 // B x T
} ModelTransformerActivations;

struct ModelTransformer {
    ModelTransformerConfiguration p_configuration;

    ModelTransformerParameters p_parameters;
    float *p_parameter_memory;
    size_t p_parameter_count;

    ModelTransformerParameters p_gradients;
    float *p_gradient_memory;

    float *p_first_moment;
    float *p_second_moment;
    int p_step;

    ModelTransformerActivations p_activations;
    float *p_activation_memory;
    ModelTransformerActivations p_activation_gradients;
    float *p_activation_gradient_memory;
    size_t p_activation_count;
    int p_batch_capacity;

    // Transposed copies used by the matmul backward pass.
    float *p_scratch_first;
    float *p_scratch_second;

    int *p_inputs;
    int *p_targets;
    int p_batch_size;
    int p_seq_length;
    bool p_has_targets;
    float p_mean_loss;

    // Key / value cache for mtr_sample: one token at a time, no recompute.
    float *p_cache_memory;
    float *p_cache_keys;        // L x T x C
    float *p_cache_values;      // L x T x C
    int *p_cache_tokens;        // T, tokens of the cached window
    int p_cache_length;         // cached positions, 0 = empty
    int p_cache_start;          // index of the window start in the caller's tokens
    float *p_token_residual;    // C
    float *p_token_norm;        // C
    float *p_token_qkv;         // 3C
    float *p_token_attention;   // C
    float *p_token_projection;  // C
    float *p_token_hidden;      // 4C
    float *p_token_activated;   // 4C
    float *p_token_scores;      // T
    float *p_token_logits;      // V

    ModelTransformerErrorMessage p_error;
};

// ---------------------------------------------------------------------------
// Memory layout
// ---------------------------------------------------------------------------

static void p_mtr_parameter_sizes(const ModelTransformerConfiguration *configuration, size_t *sizes)
{
    size_t vocab_size = (size_t)configuration->vocab_size;
    size_t context_length = (size_t)configuration->context_length;
    size_t channels = (size_t)configuration->embedding_size;
    size_t layer_count = (size_t)configuration->layer_count;

    sizes[0] = vocab_size * channels;
    sizes[1] = context_length * channels;
    sizes[2] = layer_count * channels;
    sizes[3] = layer_count * channels;
    sizes[4] = layer_count * 3 * channels * channels;
    sizes[5] = layer_count * 3 * channels;
    sizes[6] = layer_count * channels * channels;
    sizes[7] = layer_count * channels;
    sizes[8] = layer_count * channels;
    sizes[9] = layer_count * channels;
    sizes[10] = layer_count * 4 * channels * channels;
    sizes[11] = layer_count * 4 * channels;
    sizes[12] = layer_count * channels * 4 * channels;
    sizes[13] = layer_count * channels;
    sizes[14] = channels;
    sizes[15] = channels;
}

static void p_mtr_parameter_pointers(ModelTransformerParameters *parameters, float **pointers[])
{
    pointers[0] = &parameters->p_token_embedding;
    pointers[1] = &parameters->p_position_embedding;
    pointers[2] = &parameters->p_norm1_weight;
    pointers[3] = &parameters->p_norm1_bias;
    pointers[4] = &parameters->p_qkv_weight;
    pointers[5] = &parameters->p_qkv_bias;
    pointers[6] = &parameters->p_attention_projection_weight;
    pointers[7] = &parameters->p_attention_projection_bias;
    pointers[8] = &parameters->p_norm2_weight;
    pointers[9] = &parameters->p_norm2_bias;
    pointers[10] = &parameters->p_mlp_up_weight;
    pointers[11] = &parameters->p_mlp_up_bias;
    pointers[12] = &parameters->p_mlp_down_weight;
    pointers[13] = &parameters->p_mlp_down_bias;
    pointers[14] = &parameters->p_final_norm_weight;
    pointers[15] = &parameters->p_final_norm_bias;
}

static void p_mtr_activation_sizes(const ModelTransformerConfiguration *configuration, int batch_size,
                                   size_t *sizes)
{
    size_t vocab_size = (size_t)configuration->vocab_size;
    size_t context_length = (size_t)configuration->context_length;
    size_t channels = (size_t)configuration->embedding_size;
    size_t layer_count = (size_t)configuration->layer_count;
    size_t head_count = (size_t)configuration->head_count;
    size_t rows = (size_t)batch_size * context_length;
    size_t attention_size = (size_t)batch_size * head_count * context_length * context_length;

    sizes[0] = rows * channels;
    sizes[1] = layer_count * rows * channels;
    sizes[2] = layer_count * rows;
    sizes[3] = layer_count * rows;
    sizes[4] = layer_count * rows * 3 * channels;
    sizes[5] = layer_count * rows * channels;
    sizes[6] = layer_count * attention_size;
    sizes[7] = layer_count * attention_size;
    sizes[8] = layer_count * rows * channels;
    sizes[9] = layer_count * rows * channels;
    sizes[10] = layer_count * rows * channels;
    sizes[11] = layer_count * rows;
    sizes[12] = layer_count * rows;
    sizes[13] = layer_count * rows * 4 * channels;
    sizes[14] = layer_count * rows * 4 * channels;
    sizes[15] = layer_count * rows * channels;
    sizes[16] = layer_count * rows * channels;
    sizes[17] = rows * channels;
    sizes[18] = rows;
    sizes[19] = rows;
    sizes[20] = rows * vocab_size;
    sizes[21] = rows * vocab_size;
    sizes[22] = rows;
}

static void p_mtr_activation_pointers(ModelTransformerActivations *activations, float **pointers[])
{
    pointers[0] = &activations->p_encoded;
    pointers[1] = &activations->p_norm1;
    pointers[2] = &activations->p_norm1_mean;
    pointers[3] = &activations->p_norm1_inverse_std;
    pointers[4] = &activations->p_qkv;
    pointers[5] = &activations->p_attention_output;
    pointers[6] = &activations->p_attention_scores;
    pointers[7] = &activations->p_attention_weights;
    pointers[8] = &activations->p_attention_projection;
    pointers[9] = &activations->p_residual2;
    pointers[10] = &activations->p_norm2;
    pointers[11] = &activations->p_norm2_mean;
    pointers[12] = &activations->p_norm2_inverse_std;
    pointers[13] = &activations->p_mlp_hidden;
    pointers[14] = &activations->p_mlp_activated;
    pointers[15] = &activations->p_mlp_output;
    pointers[16] = &activations->p_residual3;
    pointers[17] = &activations->p_final_norm;
    pointers[18] = &activations->p_final_norm_mean;
    pointers[19] = &activations->p_final_norm_inverse_std;
    pointers[20] = &activations->p_logits;
    pointers[21] = &activations->p_probabilities;
    pointers[22] = &activations->p_losses;
}

// Allocates one zeroed block and points every tensor into it.
static float *p_mtr_allocate_tensors(float **pointers[], const size_t *sizes, int tensor_count,
                                     size_t *total_count)
{
    size_t total = 0;
    for (int i = 0; i < tensor_count; i++) {
        total += sizes[i];
    }
    float *memory = calloc(total, sizeof(float));
    if (memory == NULL) {
        return NULL;
    }
    float *cursor = memory;
    for (int i = 0; i < tensor_count; i++) {
        *pointers[i] = cursor;
        cursor += sizes[i];
    }
    *total_count = total;
    return memory;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

static void p_mtr_encoder_forward(float *output, const int *inputs, const float *token_embedding,
                                  const float *position_embedding, int batch_size, int seq_length,
                                  int channels)
{
    for (int b = 0; b < batch_size; b++) {
        for (int t = 0; t < seq_length; t++) {
            float *output_row = output + ((size_t)b * seq_length + t) * channels;
            const float *token_row = token_embedding + (size_t)inputs[b * seq_length + t] * channels;
            const float *position_row = position_embedding + (size_t)t * channels;
            for (int i = 0; i < channels; i++) {
                output_row[i] = token_row[i] + position_row[i];
            }
        }
    }
}

static void p_mtr_encoder_backward(float *token_embedding_gradient, float *position_embedding_gradient,
                                   const float *output_gradient, const int *inputs, int batch_size,
                                   int seq_length, int channels)
{
    for (int b = 0; b < batch_size; b++) {
        for (int t = 0; t < seq_length; t++) {
            const float *gradient_row = output_gradient + ((size_t)b * seq_length + t) * channels;
            float *token_row = token_embedding_gradient + (size_t)inputs[b * seq_length + t] * channels;
            float *position_row = position_embedding_gradient + (size_t)t * channels;
            for (int i = 0; i < channels; i++) {
                token_row[i] += gradient_row[i];
                position_row[i] += gradient_row[i];
            }
        }
    }
}

static void p_mtr_layer_norm_forward(float *output, float *mean, float *inverse_std, const float *input,
                                     const float *weight, const float *bias, int row_count, int channels)
{
    #pragma omp parallel for if ((size_t)row_count * channels > MTR_PARALLEL_THRESHOLD)
    for (int r = 0; r < row_count; r++) {
        const float *input_row = input + (size_t)r * channels;
        float *output_row = output + (size_t)r * channels;

        float average = 0.0f;
        for (int i = 0; i < channels; i++) {
            average += input_row[i];
        }
        average /= channels;

        float variance = 0.0f;
        for (int i = 0; i < channels; i++) {
            float shifted = input_row[i] - average;
            variance += shifted * shifted;
        }
        variance /= channels;

        float scale = 1.0f / sqrtf(variance + MTR_LAYER_NORM_EPSILON);
        for (int i = 0; i < channels; i++) {
            output_row[i] = (input_row[i] - average) * scale * weight[i] + bias[i];
        }
        mean[r] = average;
        inverse_std[r] = scale;
    }
}

static void p_mtr_layer_norm_backward(float *input_gradient, float *weight_gradient, float *bias_gradient,
                                      const float *output_gradient, const float *input, const float *weight,
                                      const float *mean, const float *inverse_std, int row_count,
                                      int channels)
{
    for (int r = 0; r < row_count; r++) {
        const float *gradient_row = output_gradient + (size_t)r * channels;
        const float *input_row = input + (size_t)r * channels;
        float *input_gradient_row = input_gradient + (size_t)r * channels;

        float gradient_mean = 0.0f;
        float gradient_normalized_mean = 0.0f;
        for (int i = 0; i < channels; i++) {
            float normalized = (input_row[i] - mean[r]) * inverse_std[r];
            float gradient = weight[i] * gradient_row[i];
            gradient_mean += gradient;
            gradient_normalized_mean += gradient * normalized;
        }
        gradient_mean /= channels;
        gradient_normalized_mean /= channels;

        for (int i = 0; i < channels; i++) {
            float normalized = (input_row[i] - mean[r]) * inverse_std[r];
            float gradient = weight[i] * gradient_row[i];
            bias_gradient[i] += gradient_row[i];
            weight_gradient[i] += normalized * gradient_row[i];
            float value = gradient - gradient_mean - normalized * gradient_normalized_mean;
            input_gradient_row[i] += value * inverse_std[r];
        }
    }
}

// One full 4 x 4 block. Fixed sizes keep all 16 sums in registers.
static void p_mtr_gemm_block(float *restrict result, const float *restrict left, const float *restrict right,
                             const float *restrict bias, int column_count, int depth, bool accumulate)
{
    float sum[4][4];
    for (int x = 0; x < 4; x++) {
        for (int y = 0; y < 4; y++) {
            sum[x][y] = accumulate ? result[(size_t)x * column_count + y] : (bias != NULL ? bias[y] : 0.0f);
        }
    }
    for (int k = 0; k < depth; k++) {
        for (int x = 0; x < 4; x++) {
            for (int y = 0; y < 4; y++) {
                sum[x][y] += left[(size_t)x * depth + k] * right[(size_t)y * depth + k];
            }
        }
    }
    for (int x = 0; x < 4; x++) {
        for (int y = 0; y < 4; y++) {
            result[(size_t)x * column_count + y] = sum[x][y];
        }
    }
}

// result[r][c] = start + sum_k left[r][k] * right[c][k]
// start is result[r][c] when accumulate is true, otherwise bias[c] (or 0).
// Works on 4 x 4 blocks of result so every loaded value is used 4 times.
static void p_mtr_gemm(float *restrict result, const float *restrict left, const float *restrict right,
                       const float *restrict bias, int row_count, int column_count, int depth, bool accumulate)
{
    int block_count = (row_count + 3) / 4;

    #pragma omp parallel for \
        if ((size_t)row_count * column_count * depth > MTR_PARALLEL_THRESHOLD)
    for (int block = 0; block < block_count; block++) {
        int row_start = block * 4;
        int rows = row_count - row_start < 4 ? row_count - row_start : 4;

        for (int column_start = 0; column_start < column_count; column_start += 4) {
            int columns = column_count - column_start < 4 ? column_count - column_start : 4;

            if (rows == 4 && columns == 4) {
                p_mtr_gemm_block(result + (size_t)row_start * column_count + column_start,
                                 left + (size_t)row_start * depth, right + (size_t)column_start * depth,
                                 bias != NULL ? bias + column_start : NULL, column_count, depth, accumulate);
                continue;
            }

            // Edge block: plain dot products.
            for (int x = 0; x < rows; x++) {
                const float *left_row = left + (size_t)(row_start + x) * depth;
                for (int y = 0; y < columns; y++) {
                    const float *right_row = right + (size_t)(column_start + y) * depth;
                    float *target = result + (size_t)(row_start + x) * column_count + column_start + y;
                    float value = accumulate ? *target : (bias != NULL ? bias[column_start + y] : 0.0f);
                    for (int k = 0; k < depth; k++) {
                        value += left_row[k] * right_row[k];
                    }
                    *target = value;
                }
            }
        }
    }
}

// destination[c][r] = source[r][c]
static void p_mtr_transpose(float *restrict destination, const float *restrict source, int row_count, int column_count)
{
    #pragma omp parallel for if ((size_t)row_count * column_count > MTR_PARALLEL_THRESHOLD)
    for (int c = 0; c < column_count; c++) {
        float *destination_row = destination + (size_t)c * row_count;
        for (int r = 0; r < row_count; r++) {
            destination_row[r] = source[(size_t)r * column_count + c];
        }
    }
}

// output[r][o] = bias[o] + sum_i input[r][i] * weight[o][i]
static void p_mtr_matmul_forward(float *output, const float *input, const float *weight, const float *bias,
                                 int row_count, int input_channels, int output_channels)
{
    p_mtr_gemm(output, input, weight, bias, row_count, output_channels, input_channels, false);
}

// Both products are rewritten as p_mtr_gemm calls on transposed copies, so
// backward runs on the same fast kernel as forward. scratch_first needs
// max(input_channels, row_count) * output_channels floats, scratch_second
// input_channels * row_count floats.
static void p_mtr_matmul_backward(float *input_gradient, float *weight_gradient, float *bias_gradient,
                                  const float *output_gradient, const float *input, const float *weight,
                                  int row_count, int input_channels, int output_channels,
                                  float *scratch_first, float *scratch_second)
{
    // input_gradient[r][i] += sum_o output_gradient[r][o] * weight[o][i]
    p_mtr_transpose(scratch_first, weight, output_channels, input_channels);
    p_mtr_gemm(input_gradient, output_gradient, scratch_first, NULL, row_count, input_channels,
               output_channels, true);

    // weight_gradient[o][i] += sum_r output_gradient[r][o] * input[r][i]
    p_mtr_transpose(scratch_first, output_gradient, row_count, output_channels);
    p_mtr_transpose(scratch_second, input, row_count, input_channels);
    p_mtr_gemm(weight_gradient, scratch_first, scratch_second, NULL, output_channels, input_channels,
               row_count, true);

    if (bias_gradient != NULL) {
        for (int o = 0; o < output_channels; o++) {
            const float *gradient_column = scratch_first + (size_t)o * row_count;
            float sum = 0.0f;
            for (int r = 0; r < row_count; r++) {
                sum += gradient_column[r];
            }
            bias_gradient[o] += sum;
        }
    }
}

// Causal multi head self attention. qkv rows hold [query | key | value].
static void p_mtr_attention_forward(float *restrict output, float *restrict scores, float *restrict weights,
                                    const float *restrict qkv,
                                    int batch_size, int seq_length, int channels, int head_count)
{
    int qkv_channels = 3 * channels;
    int head_size = channels / head_count;
    float scale = 1.0f / sqrtf((float)head_size);
    size_t work = (size_t)batch_size * head_count * seq_length * seq_length * head_size;

    #pragma omp parallel for collapse(3) if (work > MTR_PARALLEL_THRESHOLD)
    for (int b = 0; b < batch_size; b++) {
        for (int t = 0; t < seq_length; t++) {
            for (int h = 0; h < head_count; h++) {
                const float *query = qkv + ((size_t)b * seq_length + t) * qkv_channels + h * head_size;
                size_t attention_offset = (((size_t)b * head_count + h) * seq_length + t) * seq_length;
                float *score_row = scores + attention_offset;
                float *weight_row = weights + attention_offset;

                float maximum = -1e30f;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key = qkv + ((size_t)b * seq_length + t2) * qkv_channels + h * head_size
                                       + channels;
                    float value = 0.0f;
                    for (int i = 0; i < head_size; i++) {
                        value += query[i] * key[i];
                    }
                    value *= scale;
                    score_row[t2] = value;
                    if (value > maximum) {
                        maximum = value;
                    }
                }

                float sum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float exponent = expf(score_row[t2] - maximum);
                    weight_row[t2] = exponent;
                    sum += exponent;
                }
                float inverse_sum = sum == 0.0f ? 0.0f : 1.0f / sum;
                for (int t2 = 0; t2 < seq_length; t2++) {
                    weight_row[t2] = t2 <= t ? weight_row[t2] * inverse_sum : 0.0f;
                }

                float *output_row = output + ((size_t)b * seq_length + t) * channels + h * head_size;
                for (int i = 0; i < head_size; i++) {
                    output_row[i] = 0.0f;
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *value_row = qkv + ((size_t)b * seq_length + t2) * qkv_channels
                                             + h * head_size + 2 * channels;
                    float weight = weight_row[t2];
                    for (int i = 0; i < head_size; i++) {
                        output_row[i] += weight * value_row[i];
                    }
                }
            }
        }
    }
}

static void p_mtr_attention_backward(float *restrict qkv_gradient, float *restrict scores_gradient,
                                     float *restrict weights_gradient, const float *restrict output_gradient,
                                     const float *restrict qkv, const float *restrict weights,
                                     int batch_size, int seq_length, int channels, int head_count)
{
    int qkv_channels = 3 * channels;
    int head_size = channels / head_count;
    float scale = 1.0f / sqrtf((float)head_size);
    size_t work = (size_t)batch_size * head_count * seq_length * seq_length * head_size;

    // Position t writes key and value gradients of earlier positions, so
    // threads split by (batch, head) only, and t stays inside one thread.
    #pragma omp parallel for collapse(2) if (work > MTR_PARALLEL_THRESHOLD)
    for (int b = 0; b < batch_size; b++) {
        for (int h = 0; h < head_count; h++) {
            for (int t = 0; t < seq_length; t++) {
                size_t attention_offset = (((size_t)b * head_count + h) * seq_length + t) * seq_length;
                const float *weight_row = weights + attention_offset;
                float *weight_gradient_row = weights_gradient + attention_offset;
                float *score_gradient_row = scores_gradient + attention_offset;
                size_t query_offset = ((size_t)b * seq_length + t) * qkv_channels + h * head_size;
                const float *query = qkv + query_offset;
                float *query_gradient = qkv_gradient + query_offset;
                const float *gradient_row = output_gradient + ((size_t)b * seq_length + t) * channels
                                            + h * head_size;

                // Through the weighted sum of values.
                for (int t2 = 0; t2 <= t; t2++) {
                    size_t value_offset = ((size_t)b * seq_length + t2) * qkv_channels + h * head_size
                                          + 2 * channels;
                    const float *value_row = qkv + value_offset;
                    float *value_gradient = qkv_gradient + value_offset;
                    float weight = weight_row[t2];
                    float dot = 0.0f;
                    for (int i = 0; i < head_size; i++) {
                        dot += value_row[i] * gradient_row[i];
                        value_gradient[i] += weight * gradient_row[i];
                    }
                    weight_gradient_row[t2] += dot;
                }

                // Through the softmax:
                // d score[j] = weight[j] * (d weight[j] - sum_k weight[k] * d weight[k])
                float weighted_sum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    weighted_sum += weight_row[t2] * weight_gradient_row[t2];
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    score_gradient_row[t2] += weight_row[t2] * (weight_gradient_row[t2] - weighted_sum);
                }

                // Through query . key. Query and key gradients are separate
                // loops so each loop writes a single array and vectorizes.
                for (int t2 = 0; t2 <= t; t2++) {
                    const float *key = qkv + ((size_t)b * seq_length + t2) * qkv_channels + h * head_size
                                       + channels;
                    float gradient = score_gradient_row[t2] * scale;
                    for (int i = 0; i < head_size; i++) {
                        query_gradient[i] += key[i] * gradient;
                    }
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    float *key_gradient = qkv_gradient + ((size_t)b * seq_length + t2) * qkv_channels
                                          + h * head_size + channels;
                    float gradient = score_gradient_row[t2] * scale;
                    for (int i = 0; i < head_size; i++) {
                        key_gradient[i] += query[i] * gradient;
                    }
                }
            }
        }
    }
}

static void p_mtr_gelu_forward(float *output, const float *input, size_t count)
{
    #pragma omp parallel for if (count > MTR_PARALLEL_THRESHOLD)
    for (size_t i = 0; i < count; i++) {
        float x = input[i];
        float cube = 0.044715f * x * x * x;
        output[i] = 0.5f * x * (1.0f + tanhf(MTR_GELU_SCALE * (x + cube)));
    }
}

static void p_mtr_gelu_backward(float *input_gradient, const float *input, const float *output_gradient,
                                size_t count)
{
    #pragma omp parallel for if (count > MTR_PARALLEL_THRESHOLD)
    for (size_t i = 0; i < count; i++) {
        float x = input[i];
        float cube = 0.044715f * x * x * x;
        float tanh_argument = MTR_GELU_SCALE * (x + cube);
        float tanh_output = tanhf(tanh_argument);
        float cosh_output = coshf(tanh_argument);
        float sech_squared = 1.0f / (cosh_output * cosh_output);
        float local = 0.5f * (1.0f + tanh_output)
                      + x * 0.5f * sech_squared * MTR_GELU_SCALE * (1.0f + 3.0f * 0.044715f * x * x);
        input_gradient[i] += local * output_gradient[i];
    }
}

static void p_mtr_residual_forward(float *output, const float *first, const float *second, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        output[i] = first[i] + second[i];
    }
}

static void p_mtr_residual_backward(float *first_gradient, float *second_gradient,
                                    const float *output_gradient, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        first_gradient[i] += output_gradient[i];
        second_gradient[i] += output_gradient[i];
    }
}

static void p_mtr_softmax_forward(float *probabilities, const float *logits, int row_count, int vocab_size)
{
    #pragma omp parallel for if ((size_t)row_count * vocab_size > MTR_PARALLEL_THRESHOLD)
    for (int r = 0; r < row_count; r++) {
        const float *logit_row = logits + (size_t)r * vocab_size;
        float *probability_row = probabilities + (size_t)r * vocab_size;
        float maximum = -1e30f;
        for (int i = 0; i < vocab_size; i++) {
            if (logit_row[i] > maximum) {
                maximum = logit_row[i];
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            probability_row[i] = expf(logit_row[i] - maximum);
            sum += probability_row[i];
        }
        for (int i = 0; i < vocab_size; i++) {
            probability_row[i] /= sum;
        }
    }
}

static void p_mtr_cross_entropy_forward(float *losses, const float *probabilities, const int *targets,
                                        int row_count, int vocab_size)
{
    for (int r = 0; r < row_count; r++) {
        float probability = probabilities[(size_t)r * vocab_size + targets[r]];
        losses[r] = -logf(probability > 1e-30f ? probability : 1e-30f);
    }
}

static void p_mtr_cross_entropy_softmax_backward(float *logits_gradient, const float *losses_gradient,
                                                 const float *probabilities, const int *targets,
                                                 int row_count, int vocab_size)
{
    for (int r = 0; r < row_count; r++) {
        float *gradient_row = logits_gradient + (size_t)r * vocab_size;
        const float *probability_row = probabilities + (size_t)r * vocab_size;
        for (int i = 0; i < vocab_size; i++) {
            float indicator = i == targets[r] ? 1.0f : 0.0f;
            gradient_row[i] += (probability_row[i] - indicator) * losses_gradient[r];
        }
    }
}

// ---------------------------------------------------------------------------
// Lifetime
// ---------------------------------------------------------------------------

ModelTransformer *mtr_create(const ModelTransformerConfiguration *configuration)
{
    if (configuration == NULL || configuration->vocab_size <= 0 || configuration->context_length <= 0 ||
        configuration->embedding_size <= 0 || configuration->layer_count <= 0 ||
        configuration->head_count <= 0 || configuration->embedding_size % configuration->head_count != 0) {
        return NULL;
    }

    ModelTransformer *handle = calloc(1, sizeof(ModelTransformer));
    if (handle == NULL) {
        return NULL;
    }
    handle->p_configuration = *configuration;
    handle->p_mean_loss = -1.0f;

    size_t sizes[MTR_PARAMETER_TENSOR_COUNT];
    float **pointers[MTR_PARAMETER_TENSOR_COUNT];
    p_mtr_parameter_sizes(configuration, sizes);
    p_mtr_parameter_pointers(&handle->p_parameters, pointers);
    handle->p_parameter_memory = p_mtr_allocate_tensors(pointers, sizes, MTR_PARAMETER_TENSOR_COUNT,
                                                        &handle->p_parameter_count);
    if (handle->p_parameter_memory == NULL) {
        free(handle);
        return NULL;
    }
    return handle;
}

void mtr_destroy(ModelTransformer *handle)
{
    if (handle == NULL) {
        return;
    }
    free(handle->p_parameter_memory);
    free(handle->p_gradient_memory);
    free(handle->p_first_moment);
    free(handle->p_second_moment);
    free(handle->p_activation_memory);
    free(handle->p_activation_gradient_memory);
    free(handle->p_inputs);
    free(handle->p_targets);
    free(handle->p_scratch_first);
    free(handle->p_scratch_second);
    free(handle->p_cache_memory);
    free(handle->p_cache_tokens);
    free(handle);
}

void mtr_init_weights(ModelTransformer *handle, UtilRandom *random)
{
    handle->p_cache_length = 0;
    const ModelTransformerConfiguration *configuration = &handle->p_configuration;
    ModelTransformerParameters *parameters = &handle->p_parameters;
    size_t sizes[MTR_PARAMETER_TENSOR_COUNT];
    float **pointers[MTR_PARAMETER_TENSOR_COUNT];
    p_mtr_parameter_sizes(configuration, sizes);
    p_mtr_parameter_pointers(parameters, pointers);

    // Residual projections are scaled down so the residual stream does not
    // grow with depth (GPT-2 style).
    float residual_scale = 1.0f / sqrtf(2.0f * (float)configuration->layer_count);

    for (int tensor = 0; tensor < MTR_PARAMETER_TENSOR_COUNT; tensor++) {
        float *values = *pointers[tensor];
        bool is_norm_weight = values == parameters->p_norm1_weight || values == parameters->p_norm2_weight ||
                              values == parameters->p_final_norm_weight;
        bool is_bias = values == parameters->p_norm1_bias || values == parameters->p_norm2_bias ||
                       values == parameters->p_final_norm_bias || values == parameters->p_qkv_bias ||
                       values == parameters->p_attention_projection_bias ||
                       values == parameters->p_mlp_up_bias || values == parameters->p_mlp_down_bias;
        bool is_residual = values == parameters->p_attention_projection_weight ||
                           values == parameters->p_mlp_down_weight;

        for (size_t i = 0; i < sizes[tensor]; i++) {
            if (is_norm_weight) {
                values[i] = 1.0f;
            } else if (is_bias) {
                values[i] = 0.0f;
            } else {
                float deviation = MTR_INIT_STANDARD_DEVIATION * (is_residual ? residual_scale : 1.0f);
                values[i] = urn_next_gaussian(random) * deviation;
            }
        }
    }
}

const ModelTransformerConfiguration *mtr_get_configuration(const ModelTransformer *handle)
{
    return &handle->p_configuration;
}

size_t mtr_get_parameter_count(const ModelTransformer *handle)
{
    return handle->p_parameter_count;
}

// ---------------------------------------------------------------------------
// Forward / backward
// ---------------------------------------------------------------------------

static bool p_mtr_allocate_activations(ModelTransformer *handle, int batch_size)
{
    size_t sizes[MTR_ACTIVATION_TENSOR_COUNT];
    float **pointers[MTR_ACTIVATION_TENSOR_COUNT];
    p_mtr_activation_sizes(&handle->p_configuration, batch_size, sizes);
    p_mtr_activation_pointers(&handle->p_activations, pointers);
    handle->p_activation_memory = p_mtr_allocate_tensors(pointers, sizes, MTR_ACTIVATION_TENSOR_COUNT,
                                                         &handle->p_activation_count);

    size_t token_capacity = (size_t)batch_size * handle->p_configuration.context_length;
    handle->p_inputs = malloc(token_capacity * sizeof(int));
    handle->p_targets = malloc(token_capacity * sizeof(int));

    // Widest matmul side is the MLP (4C) or the output head (V).
    size_t channels = (size_t)handle->p_configuration.embedding_size;
    size_t widest = (size_t)handle->p_configuration.vocab_size;
    if (widest < 4 * channels) {
        widest = 4 * channels;
    }
    size_t longest = token_capacity > channels ? token_capacity : channels;
    handle->p_scratch_first = malloc(widest * longest * sizeof(float));
    handle->p_scratch_second = malloc(widest * token_capacity * sizeof(float));

    if (handle->p_activation_memory == NULL || handle->p_inputs == NULL || handle->p_targets == NULL ||
        handle->p_scratch_first == NULL || handle->p_scratch_second == NULL) {
        free(handle->p_activation_memory);
        free(handle->p_inputs);
        free(handle->p_targets);
        free(handle->p_scratch_first);
        free(handle->p_scratch_second);
        handle->p_activation_memory = NULL;
        handle->p_inputs = NULL;
        handle->p_targets = NULL;
        handle->p_scratch_first = NULL;
        handle->p_scratch_second = NULL;
        mtr_set_error(handle, MTE_OUT_OF_MEMORY, "out of memory allocating activations");
        return false;
    }
    handle->p_batch_capacity = batch_size;
    return true;
}

static bool p_mtr_tokens_valid(const int *tokens, size_t count, int vocab_size)
{
    for (size_t i = 0; i < count; i++) {
        if (tokens[i] < 0 || tokens[i] >= vocab_size) {
            return false;
        }
    }
    return true;
}

bool mtr_forward(ModelTransformer *handle, const int *inputs, const int *targets,
                 int batch_size, int seq_length)
{
    const ModelTransformerConfiguration *configuration = &handle->p_configuration;
    int vocab_size = configuration->vocab_size;
    int channels = configuration->embedding_size;
    int layer_count = configuration->layer_count;
    int head_count = configuration->head_count;

    if (inputs == NULL || batch_size <= 0 || seq_length <= 0 || seq_length > configuration->context_length) {
        mtr_set_error(handle, MTE_INVALID_ARGUMENT, "invalid forward arguments");
        return false;
    }
    if (handle->p_activation_memory == NULL && !p_mtr_allocate_activations(handle, batch_size)) {
        return false;
    }
    if (batch_size > handle->p_batch_capacity) {
        mtr_set_error(handle, MTE_INVALID_ARGUMENT, "batch size larger than the first forward call");
        return false;
    }

    int row_count = batch_size * seq_length;
    if (!p_mtr_tokens_valid(inputs, (size_t)row_count, vocab_size) ||
        (targets != NULL && !p_mtr_tokens_valid(targets, (size_t)row_count, vocab_size))) {
        mtr_set_error(handle, MTE_INVALID_ARGUMENT, "token out of vocabulary range");
        return false;
    }

    memcpy(handle->p_inputs, inputs, (size_t)row_count * sizeof(int));
    if (targets != NULL) {
        memcpy(handle->p_targets, targets, (size_t)row_count * sizeof(int));
    }
    handle->p_batch_size = batch_size;
    handle->p_seq_length = seq_length;
    handle->p_has_targets = targets != NULL;

    ModelTransformerParameters *parameters = &handle->p_parameters;
    ModelTransformerActivations *activations = &handle->p_activations;
    size_t row_stride = (size_t)row_count * channels;
    size_t attention_stride = (size_t)batch_size * head_count * seq_length * seq_length;

    p_mtr_encoder_forward(activations->p_encoded, inputs, parameters->p_token_embedding,
                          parameters->p_position_embedding, batch_size, seq_length, channels);

    for (int layer = 0; layer < layer_count; layer++) {
        float *residual = layer == 0 ? activations->p_encoded
                                     : activations->p_residual3 + (layer - 1) * row_stride;

        float *norm1 = activations->p_norm1 + layer * row_stride;
        float *norm1_mean = activations->p_norm1_mean + layer * row_count;
        float *norm1_inverse_std = activations->p_norm1_inverse_std + layer * row_count;
        float *qkv = activations->p_qkv + layer * row_stride * 3;
        float *attention_output = activations->p_attention_output + layer * row_stride;
        float *attention_scores = activations->p_attention_scores + layer * attention_stride;
        float *attention_weights = activations->p_attention_weights + layer * attention_stride;
        float *attention_projection = activations->p_attention_projection + layer * row_stride;
        float *residual2 = activations->p_residual2 + layer * row_stride;
        float *norm2 = activations->p_norm2 + layer * row_stride;
        float *norm2_mean = activations->p_norm2_mean + layer * row_count;
        float *norm2_inverse_std = activations->p_norm2_inverse_std + layer * row_count;
        float *mlp_hidden = activations->p_mlp_hidden + layer * row_stride * 4;
        float *mlp_activated = activations->p_mlp_activated + layer * row_stride * 4;
        float *mlp_output = activations->p_mlp_output + layer * row_stride;
        float *residual3 = activations->p_residual3 + layer * row_stride;

        p_mtr_layer_norm_forward(norm1, norm1_mean, norm1_inverse_std, residual,
                                 parameters->p_norm1_weight + layer * channels,
                                 parameters->p_norm1_bias + layer * channels, row_count, channels);
        p_mtr_matmul_forward(qkv, norm1, parameters->p_qkv_weight + (size_t)layer * 3 * channels * channels,
                             parameters->p_qkv_bias + layer * 3 * channels, row_count, channels, 3 * channels);
        p_mtr_attention_forward(attention_output, attention_scores, attention_weights, qkv,
                                batch_size, seq_length, channels, head_count);
        p_mtr_matmul_forward(attention_projection, attention_output,
                             parameters->p_attention_projection_weight + (size_t)layer * channels * channels,
                             parameters->p_attention_projection_bias + layer * channels,
                             row_count, channels, channels);
        p_mtr_residual_forward(residual2, residual, attention_projection, row_stride);
        p_mtr_layer_norm_forward(norm2, norm2_mean, norm2_inverse_std, residual2,
                                 parameters->p_norm2_weight + layer * channels,
                                 parameters->p_norm2_bias + layer * channels, row_count, channels);
        p_mtr_matmul_forward(mlp_hidden, norm2,
                             parameters->p_mlp_up_weight + (size_t)layer * 4 * channels * channels,
                             parameters->p_mlp_up_bias + layer * 4 * channels, row_count, channels,
                             4 * channels);
        p_mtr_gelu_forward(mlp_activated, mlp_hidden, row_stride * 4);
        p_mtr_matmul_forward(mlp_output, mlp_activated,
                             parameters->p_mlp_down_weight + (size_t)layer * 4 * channels * channels,
                             parameters->p_mlp_down_bias + layer * channels, row_count, 4 * channels,
                             channels);
        p_mtr_residual_forward(residual3, residual2, mlp_output, row_stride);
    }

    float *last_residual = activations->p_residual3 + (layer_count - 1) * row_stride;
    p_mtr_layer_norm_forward(activations->p_final_norm, activations->p_final_norm_mean,
                             activations->p_final_norm_inverse_std, last_residual,
                             parameters->p_final_norm_weight, parameters->p_final_norm_bias,
                             row_count, channels);
    p_mtr_matmul_forward(activations->p_logits, activations->p_final_norm, parameters->p_token_embedding,
                         NULL, row_count, channels, vocab_size);
    p_mtr_softmax_forward(activations->p_probabilities, activations->p_logits, row_count, vocab_size);

    if (targets != NULL) {
        p_mtr_cross_entropy_forward(activations->p_losses, activations->p_probabilities, targets,
                                    row_count, vocab_size);
        float total = 0.0f;
        for (int r = 0; r < row_count; r++) {
            total += activations->p_losses[r];
        }
        handle->p_mean_loss = total / row_count;
    } else {
        handle->p_mean_loss = -1.0f;
    }
    return true;
}

float mtr_get_loss(const ModelTransformer *handle)
{
    return handle->p_mean_loss;
}

void mtr_zero_grad(ModelTransformer *handle)
{
    if (handle->p_gradient_memory != NULL) {
        memset(handle->p_gradient_memory, 0, handle->p_parameter_count * sizeof(float));
    }
}

bool mtr_backward(ModelTransformer *handle)
{
    if (!handle->p_has_targets) {
        mtr_set_error(handle, MTE_INVALID_STATE, "backward needs a forward pass with targets");
        return false;
    }

    const ModelTransformerConfiguration *configuration = &handle->p_configuration;
    int vocab_size = configuration->vocab_size;
    int channels = configuration->embedding_size;
    int layer_count = configuration->layer_count;
    int head_count = configuration->head_count;
    int batch_size = handle->p_batch_size;
    int seq_length = handle->p_seq_length;

    if (handle->p_gradient_memory == NULL) {
        size_t sizes[MTR_PARAMETER_TENSOR_COUNT];
        float **pointers[MTR_PARAMETER_TENSOR_COUNT];
        size_t count = 0;
        p_mtr_parameter_sizes(configuration, sizes);
        p_mtr_parameter_pointers(&handle->p_gradients, pointers);
        handle->p_gradient_memory = p_mtr_allocate_tensors(pointers, sizes, MTR_PARAMETER_TENSOR_COUNT,
                                                           &count);
        if (handle->p_gradient_memory == NULL) {
            mtr_set_error(handle, MTE_OUT_OF_MEMORY, "out of memory allocating gradients");
            return false;
        }
    }
    if (handle->p_activation_gradient_memory == NULL) {
        size_t sizes[MTR_ACTIVATION_TENSOR_COUNT];
        float **pointers[MTR_ACTIVATION_TENSOR_COUNT];
        size_t count = 0;
        p_mtr_activation_sizes(configuration, handle->p_batch_capacity, sizes);
        p_mtr_activation_pointers(&handle->p_activation_gradients, pointers);
        handle->p_activation_gradient_memory = p_mtr_allocate_tensors(pointers, sizes,
                                                                      MTR_ACTIVATION_TENSOR_COUNT, &count);
        if (handle->p_activation_gradient_memory == NULL) {
            mtr_set_error(handle, MTE_OUT_OF_MEMORY, "out of memory allocating activation gradients");
            return false;
        }
    } else {
        memset(handle->p_activation_gradient_memory, 0, handle->p_activation_count * sizeof(float));
    }

    ModelTransformerParameters *parameters = &handle->p_parameters;
    ModelTransformerParameters *gradients = &handle->p_gradients;
    ModelTransformerActivations *activations = &handle->p_activations;
    ModelTransformerActivations *activation_gradients = &handle->p_activation_gradients;
    int row_count = batch_size * seq_length;
    size_t row_stride = (size_t)row_count * channels;
    size_t attention_stride = (size_t)batch_size * head_count * seq_length * seq_length;

    // The loss is the mean over all positions.
    float loss_gradient = 1.0f / (float)row_count;
    for (int r = 0; r < row_count; r++) {
        activation_gradients->p_losses[r] = loss_gradient;
    }

    p_mtr_cross_entropy_softmax_backward(activation_gradients->p_logits, activation_gradients->p_losses,
                                         activations->p_probabilities, handle->p_targets,
                                         row_count, vocab_size);
    p_mtr_matmul_backward(activation_gradients->p_final_norm, gradients->p_token_embedding, NULL,
                          activation_gradients->p_logits, activations->p_final_norm,
                          parameters->p_token_embedding, row_count, channels, vocab_size,
                              handle->p_scratch_first, handle->p_scratch_second);

    float *last_residual = activations->p_residual3 + (layer_count - 1) * row_stride;
    float *last_residual_gradient = activation_gradients->p_residual3 + (layer_count - 1) * row_stride;
    p_mtr_layer_norm_backward(last_residual_gradient, gradients->p_final_norm_weight,
                              gradients->p_final_norm_bias, activation_gradients->p_final_norm, last_residual,
                              parameters->p_final_norm_weight, activations->p_final_norm_mean,
                              activations->p_final_norm_inverse_std, row_count, channels);

    for (int layer = layer_count - 1; layer >= 0; layer--) {
        float *residual = layer == 0 ? activations->p_encoded
                                     : activations->p_residual3 + (layer - 1) * row_stride;
        float *residual_gradient = layer == 0 ? activation_gradients->p_encoded
                                              : activation_gradients->p_residual3 + (layer - 1) * row_stride;

        size_t channel_offset = (size_t)layer * channels;
        size_t square_offset = (size_t)layer * channels * channels;

        // Activations of this layer.
        float *norm1 = activations->p_norm1 + layer * row_stride;
        float *norm1_mean = activations->p_norm1_mean + layer * row_count;
        float *norm1_inverse_std = activations->p_norm1_inverse_std + layer * row_count;
        float *qkv = activations->p_qkv + layer * row_stride * 3;
        float *attention_output = activations->p_attention_output + layer * row_stride;
        float *attention_weights = activations->p_attention_weights + layer * attention_stride;
        float *residual2 = activations->p_residual2 + layer * row_stride;
        float *norm2 = activations->p_norm2 + layer * row_stride;
        float *norm2_mean = activations->p_norm2_mean + layer * row_count;
        float *norm2_inverse_std = activations->p_norm2_inverse_std + layer * row_count;
        float *mlp_hidden = activations->p_mlp_hidden + layer * row_stride * 4;
        float *mlp_activated = activations->p_mlp_activated + layer * row_stride * 4;

        // Their gradients.
        float *norm1_gradient = activation_gradients->p_norm1 + layer * row_stride;
        float *qkv_gradient = activation_gradients->p_qkv + layer * row_stride * 3;
        float *attention_output_gradient = activation_gradients->p_attention_output + layer * row_stride;
        float *attention_scores_gradient = activation_gradients->p_attention_scores + layer * attention_stride;
        float *attention_weights_gradient = activation_gradients->p_attention_weights + layer * attention_stride;
        float *attention_projection_gradient = activation_gradients->p_attention_projection + layer * row_stride;
        float *residual2_gradient = activation_gradients->p_residual2 + layer * row_stride;
        float *norm2_gradient = activation_gradients->p_norm2 + layer * row_stride;
        float *mlp_hidden_gradient = activation_gradients->p_mlp_hidden + layer * row_stride * 4;
        float *mlp_activated_gradient = activation_gradients->p_mlp_activated + layer * row_stride * 4;
        float *mlp_output_gradient = activation_gradients->p_mlp_output + layer * row_stride;
        float *residual3_gradient = activation_gradients->p_residual3 + layer * row_stride;

        p_mtr_residual_backward(residual2_gradient, mlp_output_gradient, residual3_gradient, row_stride);
        p_mtr_matmul_backward(mlp_activated_gradient, gradients->p_mlp_down_weight + square_offset * 4,
                              gradients->p_mlp_down_bias + channel_offset, mlp_output_gradient, mlp_activated,
                              parameters->p_mlp_down_weight + square_offset * 4, row_count, 4 * channels,
                              channels,
                              handle->p_scratch_first, handle->p_scratch_second);
        p_mtr_gelu_backward(mlp_hidden_gradient, mlp_hidden, mlp_activated_gradient, row_stride * 4);
        p_mtr_matmul_backward(norm2_gradient, gradients->p_mlp_up_weight + square_offset * 4,
                              gradients->p_mlp_up_bias + channel_offset * 4, mlp_hidden_gradient, norm2,
                              parameters->p_mlp_up_weight + square_offset * 4, row_count, channels,
                              4 * channels,
                              handle->p_scratch_first, handle->p_scratch_second);
        p_mtr_layer_norm_backward(residual2_gradient, gradients->p_norm2_weight + channel_offset,
                                  gradients->p_norm2_bias + channel_offset, norm2_gradient, residual2,
                                  parameters->p_norm2_weight + channel_offset, norm2_mean, norm2_inverse_std,
                                  row_count, channels);
        p_mtr_residual_backward(residual_gradient, attention_projection_gradient, residual2_gradient,
                                row_stride);
        p_mtr_matmul_backward(attention_output_gradient, gradients->p_attention_projection_weight + square_offset,
                              gradients->p_attention_projection_bias + channel_offset,
                              attention_projection_gradient, attention_output,
                              parameters->p_attention_projection_weight + square_offset, row_count, channels,
                              channels,
                              handle->p_scratch_first, handle->p_scratch_second);
        p_mtr_attention_backward(qkv_gradient, attention_scores_gradient, attention_weights_gradient,
                                 attention_output_gradient, qkv, attention_weights, batch_size, seq_length,
                                 channels, head_count);
        p_mtr_matmul_backward(norm1_gradient, gradients->p_qkv_weight + square_offset * 3,
                              gradients->p_qkv_bias + channel_offset * 3, qkv_gradient, norm1,
                              parameters->p_qkv_weight + square_offset * 3, row_count, channels,
                              3 * channels,
                              handle->p_scratch_first, handle->p_scratch_second);
        p_mtr_layer_norm_backward(residual_gradient, gradients->p_norm1_weight + channel_offset,
                                  gradients->p_norm1_bias + channel_offset, norm1_gradient, residual,
                                  parameters->p_norm1_weight + channel_offset, norm1_mean, norm1_inverse_std,
                                  row_count, channels);
    }

    p_mtr_encoder_backward(gradients->p_token_embedding, gradients->p_position_embedding,
                           activation_gradients->p_encoded, handle->p_inputs, batch_size, seq_length,
                           channels);
    return true;
}

float mtr_clip_gradients(ModelTransformer *handle, float max_norm)
{
    if (handle->p_gradient_memory == NULL) {
        return 0.0f;
    }
    double sum = 0.0;
    #pragma omp parallel for reduction(+:sum) if (handle->p_parameter_count > MTR_PARALLEL_THRESHOLD)
    for (size_t i = 0; i < handle->p_parameter_count; i++) {
        sum += (double)handle->p_gradient_memory[i] * handle->p_gradient_memory[i];
    }
    float norm = (float)sqrt(sum);
    if (max_norm > 0.0f && norm > max_norm) {
        float scale = max_norm / norm;
        #pragma omp parallel for if (handle->p_parameter_count > MTR_PARALLEL_THRESHOLD)
        for (size_t i = 0; i < handle->p_parameter_count; i++) {
            handle->p_gradient_memory[i] *= scale;
        }
    }
    return norm;
}

bool mtr_update(ModelTransformer *handle, float learning_rate, float beta1, float beta2,
                float epsilon, float weight_decay)
{
    if (handle->p_gradient_memory == NULL) {
        mtr_set_error(handle, MTE_INVALID_STATE, "update needs a backward pass first");
        return false;
    }
    if (handle->p_first_moment == NULL) {
        handle->p_first_moment = calloc(handle->p_parameter_count, sizeof(float));
        handle->p_second_moment = calloc(handle->p_parameter_count, sizeof(float));
        if (handle->p_first_moment == NULL || handle->p_second_moment == NULL) {
            free(handle->p_first_moment);
            free(handle->p_second_moment);
            handle->p_first_moment = NULL;
            handle->p_second_moment = NULL;
            mtr_set_error(handle, MTE_OUT_OF_MEMORY, "out of memory allocating optimizer state");
            return false;
        }
    }

    handle->p_step++;
    handle->p_cache_length = 0; // weights changed
    float first_correction = 1.0f - powf(beta1, (float)handle->p_step);
    float second_correction = 1.0f - powf(beta2, (float)handle->p_step);

    #pragma omp parallel for if (handle->p_parameter_count > MTR_PARALLEL_THRESHOLD)
    for (size_t i = 0; i < handle->p_parameter_count; i++) {
        float parameter = handle->p_parameter_memory[i];
        float gradient = handle->p_gradient_memory[i];
        float first = beta1 * handle->p_first_moment[i] + (1.0f - beta1) * gradient;
        float second = beta2 * handle->p_second_moment[i] + (1.0f - beta2) * gradient * gradient;
        handle->p_first_moment[i] = first;
        handle->p_second_moment[i] = second;
        float first_corrected = first / first_correction;
        float second_corrected = second / second_correction;
        handle->p_parameter_memory[i] -= learning_rate
            * (first_corrected / (sqrtf(second_corrected) + epsilon) + weight_decay * parameter);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Sampling with a key / value cache
// ---------------------------------------------------------------------------

static bool p_mtr_allocate_cache(ModelTransformer *handle)
{
    const ModelTransformerConfiguration *configuration = &handle->p_configuration;
    size_t channels = (size_t)configuration->embedding_size;
    size_t context_length = (size_t)configuration->context_length;
    size_t cache_size = (size_t)configuration->layer_count * context_length * channels;
    size_t token_size = channels * 15 + context_length + (size_t)configuration->vocab_size;

    handle->p_cache_memory = malloc((2 * cache_size + token_size) * sizeof(float));
    handle->p_cache_tokens = malloc(context_length * sizeof(int));
    if (handle->p_cache_memory == NULL || handle->p_cache_tokens == NULL) {
        free(handle->p_cache_memory);
        free(handle->p_cache_tokens);
        handle->p_cache_memory = NULL;
        handle->p_cache_tokens = NULL;
        mtr_set_error(handle, MTE_OUT_OF_MEMORY, "out of memory allocating the sampling cache");
        return false;
    }

    float *cursor = handle->p_cache_memory;
    handle->p_cache_keys = cursor;
    cursor += cache_size;
    handle->p_cache_values = cursor;
    cursor += cache_size;
    handle->p_token_residual = cursor;
    cursor += channels;
    handle->p_token_norm = cursor;
    cursor += channels;
    handle->p_token_qkv = cursor;
    cursor += 3 * channels;
    handle->p_token_attention = cursor;
    cursor += channels;
    handle->p_token_projection = cursor;
    cursor += channels;
    handle->p_token_hidden = cursor;
    cursor += 4 * channels;
    handle->p_token_activated = cursor;
    cursor += 4 * channels;
    handle->p_token_scores = cursor;
    cursor += context_length;
    handle->p_token_logits = cursor;

    handle->p_cache_length = 0;
    return true;
}

// Runs one token at the next free cache position and leaves its logits in
// p_token_logits. Keys and values of earlier positions come from the cache.
static void p_mtr_forward_token(ModelTransformer *handle, int token)
{
    const ModelTransformerConfiguration *configuration = &handle->p_configuration;
    const ModelTransformerParameters *parameters = &handle->p_parameters;
    int channels = configuration->embedding_size;
    int head_count = configuration->head_count;
    int head_size = channels / head_count;
    int position = handle->p_cache_length;
    size_t layer_stride = (size_t)configuration->context_length * channels;
    float scale = 1.0f / sqrtf((float)head_size);
    float mean = 0.0f;
    float inverse_std = 0.0f;

    float *residual = handle->p_token_residual;
    float *norm = handle->p_token_norm;
    float *qkv = handle->p_token_qkv;
    float *attention = handle->p_token_attention;
    float *projection = handle->p_token_projection;
    float *hidden = handle->p_token_hidden;
    float *activated = handle->p_token_activated;
    float *scores = handle->p_token_scores;

    for (int i = 0; i < channels; i++) {
        residual[i] = parameters->p_token_embedding[(size_t)token * channels + i]
                      + parameters->p_position_embedding[(size_t)position * channels + i];
    }

    for (int layer = 0; layer < configuration->layer_count; layer++) {
        size_t channel_offset = (size_t)layer * channels;
        size_t square_offset = (size_t)layer * channels * channels;
        float *keys = handle->p_cache_keys + layer * layer_stride;
        float *values = handle->p_cache_values + layer * layer_stride;

        p_mtr_layer_norm_forward(norm, &mean, &inverse_std, residual, parameters->p_norm1_weight + channel_offset,
                                 parameters->p_norm1_bias + channel_offset, 1, channels);
        p_mtr_matmul_forward(qkv, norm, parameters->p_qkv_weight + square_offset * 3,
                             parameters->p_qkv_bias + channel_offset * 3, 1, channels, 3 * channels);
        memcpy(keys + (size_t)position * channels, qkv + channels, (size_t)channels * sizeof(float));
        memcpy(values + (size_t)position * channels, qkv + 2 * channels, (size_t)channels * sizeof(float));

        for (int h = 0; h < head_count; h++) {
            const float *query = qkv + h * head_size;
            float maximum = -1e30f;
            for (int t = 0; t <= position; t++) {
                const float *key = keys + (size_t)t * channels + h * head_size;
                float value = 0.0f;
                for (int i = 0; i < head_size; i++) {
                    value += query[i] * key[i];
                }
                scores[t] = value * scale;
                if (scores[t] > maximum) {
                    maximum = scores[t];
                }
            }
            float sum = 0.0f;
            for (int t = 0; t <= position; t++) {
                scores[t] = expf(scores[t] - maximum);
                sum += scores[t];
            }
            float *output = attention + h * head_size;
            for (int i = 0; i < head_size; i++) {
                output[i] = 0.0f;
            }
            for (int t = 0; t <= position; t++) {
                const float *value_row = values + (size_t)t * channels + h * head_size;
                float weight = scores[t] / sum;
                for (int i = 0; i < head_size; i++) {
                    output[i] += weight * value_row[i];
                }
            }
        }

        p_mtr_matmul_forward(projection, attention, parameters->p_attention_projection_weight + square_offset,
                             parameters->p_attention_projection_bias + channel_offset, 1, channels, channels);
        for (int i = 0; i < channels; i++) {
            residual[i] += projection[i];
        }

        p_mtr_layer_norm_forward(norm, &mean, &inverse_std, residual, parameters->p_norm2_weight + channel_offset,
                                 parameters->p_norm2_bias + channel_offset, 1, channels);
        p_mtr_matmul_forward(hidden, norm, parameters->p_mlp_up_weight + square_offset * 4,
                             parameters->p_mlp_up_bias + channel_offset * 4, 1, channels, 4 * channels);
        p_mtr_gelu_forward(activated, hidden, (size_t)channels * 4);
        p_mtr_matmul_forward(projection, activated, parameters->p_mlp_down_weight + square_offset * 4,
                             parameters->p_mlp_down_bias + channel_offset, 1, 4 * channels, channels);
        for (int i = 0; i < channels; i++) {
            residual[i] += projection[i];
        }
    }

    p_mtr_layer_norm_forward(norm, &mean, &inverse_std, residual, parameters->p_final_norm_weight,
                             parameters->p_final_norm_bias, 1, channels);
    p_mtr_matmul_forward(handle->p_token_logits, norm, parameters->p_token_embedding, NULL, 1, channels,
                         configuration->vocab_size);

    handle->p_cache_tokens[position] = token;
    handle->p_cache_length++;
}

const float *mtr_predict(ModelTransformer *handle, const int *tokens, int token_count)
{
    if (tokens == NULL || token_count <= 0) {
        mtr_set_error(handle, MTE_INVALID_ARGUMENT, "prediction needs at least one token");
        return NULL;
    }
    int context_length = handle->p_configuration.context_length;
    int vocab_size = handle->p_configuration.vocab_size;
    if (handle->p_cache_memory == NULL && !p_mtr_allocate_cache(handle)) {
        return NULL;
    }

    // Keep the cached positions that still match the new tokens. Appending
    // reuses everything, an edit near the end only recomputes the tail.
    int start = handle->p_cache_start;
    int window_length = token_count - start;
    int common = 0;
    if (handle->p_cache_length > 0 && start < token_count && window_length <= context_length) {
        int limit = handle->p_cache_length < window_length ? handle->p_cache_length : window_length;
        while (common < limit && tokens[start + common] == handle->p_cache_tokens[common]) {
            common++;
        }
        // The stored logits belong to the last cached position, so they are
        // only valid when the tokens are exactly the cached ones.
        bool same = common == handle->p_cache_length && common == window_length;
        if (common == window_length && !same) {
            common--;
        }
    }
    if (common == 0) {
        // Past the context the window jumps forward, keeping the newest half,
        // so the cache is rebuilt once every context_length / 2 tokens.
        start = token_count <= context_length ? 0 : token_count - (context_length + 1) / 2;
        handle->p_cache_start = start;
    }
    handle->p_cache_length = common;

    if (!p_mtr_tokens_valid(tokens + start + common, (size_t)(token_count - start - common), vocab_size)) {
        mtr_set_error(handle, MTE_INVALID_ARGUMENT, "token out of vocabulary range");
        handle->p_cache_length = 0;
        return NULL;
    }
    for (int i = start + common; i < token_count; i++) {
        p_mtr_forward_token(handle, tokens[i]);
    }
    return handle->p_token_logits;
}

int mtr_sample(ModelTransformer *handle, UtilRandom *random, const int *tokens, int token_count,
               float temperature)
{
    const float *logits = mtr_predict(handle, tokens, token_count);
    if (logits == NULL) {
        return -1;
    }
    int vocab_size = handle->p_configuration.vocab_size;

    int best = 0;
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    if (temperature <= 0.0f) {
        return best;
    }

    // Softmax with temperature, then draw from the distribution.
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        sum += expf((logits[i] - logits[best]) / temperature);
    }
    float threshold = urn_next_float(random) * sum;
    float cumulative = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        cumulative += expf((logits[i] - logits[best]) / temperature);
        if (cumulative > threshold) {
            return i;
        }
    }
    return vocab_size - 1;
}

// ---------------------------------------------------------------------------
// Checkpoint
// ---------------------------------------------------------------------------

bool mtr_write(ModelTransformer *handle, FILE *file)
{
    const ModelTransformerConfiguration *configuration = &handle->p_configuration;
    int header[7] = {
        MTR_FILE_MAGIC,
        MTR_FILE_VERSION,
        configuration->vocab_size,
        configuration->context_length,
        configuration->embedding_size,
        configuration->layer_count,
        configuration->head_count
    };
    if (fwrite(header, sizeof(int), 7, file) != 7 ||
        fwrite(handle->p_parameter_memory, sizeof(float), handle->p_parameter_count, file)
            != handle->p_parameter_count) {
        mtr_set_error(handle, MTE_IO, "failed to write model");
        return false;
    }
    return true;
}

bool mtr_read_configuration(FILE *file, ModelTransformerConfiguration *configuration)
{
    int header[7];
    if (fread(header, sizeof(int), 7, file) != 7) {
        return false;
    }
    if (header[0] != MTR_FILE_MAGIC || header[1] != MTR_FILE_VERSION) {
        return false;
    }
    configuration->vocab_size = header[2];
    configuration->context_length = header[3];
    configuration->embedding_size = header[4];
    configuration->layer_count = header[5];
    configuration->head_count = header[6];
    return true;
}

bool mtr_read_parameters(ModelTransformer *handle, FILE *file)
{
    handle->p_cache_length = 0;
    if (fread(handle->p_parameter_memory, sizeof(float), handle->p_parameter_count, file)
        != handle->p_parameter_count) {
        mtr_set_error(handle, MTE_IO, "failed to read model parameters");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

const ModelTransformerErrorMessage *mtr_get_error(const ModelTransformer *handle)
{
    return &handle->p_error;
}

ModelTransformerErrorType mtr_get_error_code(const ModelTransformer *handle)
{
    return handle->p_error.error_code;
}

void mtr_set_error(ModelTransformer *handle, ModelTransformerErrorType code, const char *message)
{
    handle->p_error.error_code = code;
    snprintf(handle->p_error.error_message, sizeof(handle->p_error.error_message), "%s", message);
}

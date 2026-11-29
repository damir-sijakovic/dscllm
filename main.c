// dscllm - tiny LLM in C.
//
//   ./build/dscllm train    <text_file> <model_file> [steps] [vocab_size]
//   ./build/dscllm generate <model_file> [prompt] [length] [temperature]
//
// length is in tokens. Thread count: OMP_NUM_THREADS, default physical cores.

#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "model/model_transformer.h"
#include "text/text_dataset.h"
#include "text/text_tokenizer.h"
#include "util/util_random.h"

#define DEFAULT_TRAIN_STEPS 2000
#define DEFAULT_VOCAB_SIZE 512
#define BATCH_SIZE 16
#define CONTEXT_LENGTH 64
#define EMBEDDING_SIZE 64
#define LAYER_COUNT 2
#define HEAD_COUNT 4

#define LEARNING_RATE 3e-3f
#define MINIMUM_LEARNING_RATE 3e-4f
#define WARMUP_STEPS 100
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.99f
#define ADAM_EPSILON 1e-8f
#define WEIGHT_DECAY 0.01f
#define GRADIENT_CLIP 1.0f

#define VALIDATION_FRACTION 0.1f
#define VALIDATION_BATCHES 8
#define LOG_INTERVAL 50
#define EVALUATION_INTERVAL 250
#define PREVIEW_LENGTH 200

#define DEFAULT_GENERATE_LENGTH 500
#define DEFAULT_TEMPERATURE 0.8f
#define RANDOM_SEED 1337
#define PI_VALUE 3.14159265358979323846f

static char *p_main_read_file(const char *path, size_t *length)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    fseek(file, 0, SEEK_END);
    long file_size = ftell(file);
    fseek(file, 0, SEEK_SET);
    if (file_size <= 0) {
        fclose(file);
        return NULL;
    }
    char *buffer = malloc((size_t)file_size + 1);
    if (buffer == NULL) {
        fclose(file);
        return NULL;
    }
    size_t read_count = fread(buffer, 1, (size_t)file_size, file);
    fclose(file);
    buffer[read_count] = '\0';
    *length = read_count;
    return buffer;
}

// Counts CPUs that are the first hardware thread of their core (Linux sysfs).
// Returns 0 when the topology is not available.
static int p_main_physical_core_count(void)
{
    int count = 0;
    for (int cpu = 0; cpu < 4096; cpu++) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE *file = fopen(path, "r");
        if (file == NULL) {
            break;
        }
        int first_sibling = -1;
        if (fscanf(file, "%d", &first_sibling) == 1 && first_sibling == cpu) {
            count++;
        }
        fclose(file);
    }
    return count;
}

static void p_main_print_token(const TextTokenizer *tokenizer, int token)
{
    size_t length = 0;
    const char *bytes = ttk_decode(tokenizer, token, &length);
    fwrite(bytes, 1, length, stdout);
}

static double p_main_seconds(void)
{
    struct timespec now;
    timespec_get(&now, TIME_UTC);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

// Linear warmup, then cosine decay down to MINIMUM_LEARNING_RATE.
static float p_main_learning_rate(int step, int total_steps)
{
    if (step < WARMUP_STEPS) {
        return LEARNING_RATE * (float)(step + 1) / (float)WARMUP_STEPS;
    }
    int decay_steps = total_steps - WARMUP_STEPS;
    float progress = decay_steps > 0 ? (float)(step - WARMUP_STEPS) / (float)decay_steps : 1.0f;
    return MINIMUM_LEARNING_RATE
           + 0.5f * (LEARNING_RATE - MINIMUM_LEARNING_RATE) * (1.0f + cosf(PI_VALUE * progress));
}

static float p_main_evaluate(ModelTransformer *model, TextDataset *dataset, UtilRandom *random,
                             TextDatasetSplitType split, int *inputs, int *targets)
{
    float total = 0.0f;
    for (int i = 0; i < VALIDATION_BATCHES; i++) {
        if (!tds_next_batch(dataset, random, split, BATCH_SIZE, CONTEXT_LENGTH, inputs, targets) ||
            !mtr_forward(model, inputs, targets, BATCH_SIZE, CONTEXT_LENGTH)) {
            return -1.0f;
        }
        total += mtr_get_loss(model);
    }
    return total / VALIDATION_BATCHES;
}

// Prints prompt followed by length generated tokens.
static bool p_main_generate_text(ModelTransformer *model, TextTokenizer *tokenizer, UtilRandom *random,
                                 const char *prompt, int length, float temperature)
{
    size_t prompt_length = strlen(prompt);
    int *tokens = malloc((prompt_length + (size_t)length + 1) * sizeof(int));
    if (tokens == NULL) {
        return false;
    }

    int token_count = (int)ttk_encode(tokenizer, prompt, prompt_length, tokens);
    if (token_count == 0) {
        // Start from a newline when the prompt is empty or unknown.
        token_count = (int)ttk_encode(tokenizer, "\n", 1, tokens);
        if (token_count == 0) {
            tokens[0] = 0;
            token_count = 1;
        }
    }

    for (int i = 0; i < token_count; i++) {
        p_main_print_token(tokenizer, tokens[i]);
    }
    for (int i = 0; i < length; i++) {
        int next = mtr_sample(model, random, tokens, token_count, temperature);
        if (next < 0) {
            fprintf(stderr, "\nerror: %s\n", mtr_get_error(model)->error_message);
            free(tokens);
            return false;
        }
        tokens[token_count] = next;
        token_count++;
        p_main_print_token(tokenizer, next);
        fflush(stdout);
    }
    putchar('\n');
    free(tokens);
    return true;
}

static bool p_main_save(const char *path, TextTokenizer *tokenizer, ModelTransformer *model)
{
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        fprintf(stderr, "error: cannot open %s for writing\n", path);
        return false;
    }
    bool written = ttk_write(tokenizer, file) && mtr_write(model, file);
    if (fclose(file) != 0) {
        written = false;
    }
    if (!written) {
        fprintf(stderr, "error: failed to write %s\n", path);
    }
    return written;
}

static int p_main_train(const char *text_path, const char *model_path, int total_steps, int vocab_size)
{
    int result = EXIT_FAILURE;
    char *text = NULL;
    int *all_tokens = NULL;
    int *inputs = NULL;
    int *targets = NULL;
    TextTokenizer *tokenizer = NULL;
    TextDataset *dataset = NULL;
    ModelTransformer *model = NULL;
    UtilRandom *random = urn_create(RANDOM_SEED);

    size_t text_length = 0;
    text = p_main_read_file(text_path, &text_length);
    if (text == NULL) {
        fprintf(stderr, "error: cannot read %s\n", text_path);
        goto cleanup;
    }

    tokenizer = ttk_create();
    dataset = tds_create();
    all_tokens = malloc(text_length * sizeof(int));
    inputs = malloc((size_t)BATCH_SIZE * CONTEXT_LENGTH * sizeof(int));
    targets = malloc((size_t)BATCH_SIZE * CONTEXT_LENGTH * sizeof(int));
    if (random == NULL || tokenizer == NULL || dataset == NULL || all_tokens == NULL || inputs == NULL ||
        targets == NULL) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }

    double tokenizer_start = p_main_seconds();
    if (!ttk_build(tokenizer, text, text_length, vocab_size)) {
        fprintf(stderr, "error: %s\n", ttk_get_error(tokenizer)->error_message);
        goto cleanup;
    }
    size_t token_count = ttk_encode(tokenizer, text, text_length, all_tokens);
    printf("tokenizer: %d tokens (%d bytes + %d merges), %.1fs\n", ttk_get_vocab_size(tokenizer),
           ttk_get_base_count(tokenizer), ttk_get_vocab_size(tokenizer) - ttk_get_base_count(tokenizer),
           p_main_seconds() - tokenizer_start);
    printf("text: %zu bytes -> %zu tokens (%.2f bytes per token)\n", text_length, token_count,
           token_count > 0 ? (double)text_length / (double)token_count : 0.0);
    if (!tds_set_tokens(dataset, all_tokens, token_count, VALIDATION_FRACTION)) {
        fprintf(stderr, "error: %s\n", tds_get_error(dataset)->error_message);
        goto cleanup;
    }

    ModelTransformerConfiguration configuration = {
        .vocab_size = ttk_get_vocab_size(tokenizer),
        .context_length = CONTEXT_LENGTH,
        .embedding_size = EMBEDDING_SIZE,
        .layer_count = LAYER_COUNT,
        .head_count = HEAD_COUNT
    };
    model = mtr_create(&configuration);
    if (model == NULL) {
        fprintf(stderr, "error: cannot create model\n");
        goto cleanup;
    }
    mtr_init_weights(model, random);

    printf("model: %d layers, %d heads, %d channels, context %d, %zu parameters\n",
           configuration.layer_count, configuration.head_count, configuration.embedding_size,
           configuration.context_length, mtr_get_parameter_count(model));
    printf("training for %d steps, batch %d, %d threads\n\n", total_steps, BATCH_SIZE, omp_get_max_threads());

    double start_time = p_main_seconds();
    float smoothed_loss = -1.0f;
    for (int step = 0; step < total_steps; step++) {
        if (!tds_next_batch(dataset, random, TSP_TRAIN, BATCH_SIZE, CONTEXT_LENGTH, inputs, targets)) {
            fprintf(stderr, "error: %s\n", tds_get_error(dataset)->error_message);
            goto cleanup;
        }
        float learning_rate = p_main_learning_rate(step, total_steps);
        if (!mtr_forward(model, inputs, targets, BATCH_SIZE, CONTEXT_LENGTH)) {
            fprintf(stderr, "error: %s\n", mtr_get_error(model)->error_message);
            goto cleanup;
        }
        mtr_zero_grad(model);
        if (!mtr_backward(model)) {
            fprintf(stderr, "error: %s\n", mtr_get_error(model)->error_message);
            goto cleanup;
        }
        float gradient_norm = mtr_clip_gradients(model, GRADIENT_CLIP);
        if (!mtr_update(model, learning_rate, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, WEIGHT_DECAY)) {
            fprintf(stderr, "error: %s\n", mtr_get_error(model)->error_message);
            goto cleanup;
        }

        float loss = mtr_get_loss(model);
        smoothed_loss = smoothed_loss < 0.0f ? loss : 0.9f * smoothed_loss + 0.1f * loss;

        if (step % LOG_INTERVAL == 0 || step == total_steps - 1) {
            double elapsed = p_main_seconds() - start_time;
            printf("step %5d | loss %.4f | lr %.2e | grad norm %.3f | %.1fs\n",
                   step, smoothed_loss, learning_rate, gradient_norm, elapsed);
            fflush(stdout);
        }
        if ((step > 0 && step % EVALUATION_INTERVAL == 0) || step == total_steps - 1) {
            float validation_loss = p_main_evaluate(model, dataset, random, TSP_VALIDATION, inputs, targets);
            if (validation_loss < 0.0f) {
                printf("validation: skipped (%s)\n", tds_get_error(dataset)->error_message);
            } else {
                printf("validation loss %.4f\n", validation_loss);
            }
            printf("--- sample ---\n");
            p_main_generate_text(model, tokenizer, random, "", PREVIEW_LENGTH, DEFAULT_TEMPERATURE);
            printf("--------------\n");
        }
    }

    if (!p_main_save(model_path, tokenizer, model)) {
        goto cleanup;
    }
    printf("\nsaved model to %s\n", model_path);
    result = EXIT_SUCCESS;

cleanup:
    mtr_destroy(model);
    tds_destroy(dataset);
    ttk_destroy(tokenizer);
    urn_destroy(random);
    free(targets);
    free(inputs);
    free(all_tokens);
    free(text);
    return result;
}

static int p_main_generate(const char *model_path, const char *prompt, int length, float temperature)
{
    int result = EXIT_FAILURE;
    TextTokenizer *tokenizer = ttk_create();
    ModelTransformer *model = NULL;
    UtilRandom *random = urn_create((uint64_t)time(NULL));
    FILE *file = fopen(model_path, "rb");

    if (file == NULL) {
        fprintf(stderr, "error: cannot open %s\n", model_path);
        goto cleanup;
    }
    if (tokenizer == NULL || random == NULL) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }
    if (!ttk_read(tokenizer, file)) {
        fprintf(stderr, "error: %s\n", ttk_get_error(tokenizer)->error_message);
        goto cleanup;
    }

    ModelTransformerConfiguration configuration;
    if (!mtr_read_configuration(file, &configuration)) {
        fprintf(stderr, "error: %s is not a model file\n", model_path);
        goto cleanup;
    }
    if (configuration.vocab_size != ttk_get_vocab_size(tokenizer)) {
        fprintf(stderr, "error: vocabulary mismatch in %s\n", model_path);
        goto cleanup;
    }
    model = mtr_create(&configuration);
    if (model == NULL) {
        fprintf(stderr, "error: invalid model configuration\n");
        goto cleanup;
    }
    if (!mtr_read_parameters(model, file)) {
        fprintf(stderr, "error: %s\n", mtr_get_error(model)->error_message);
        goto cleanup;
    }

    if (p_main_generate_text(model, tokenizer, random, prompt, length, temperature)) {
        result = EXIT_SUCCESS;
    }

cleanup:
    if (file != NULL) {
        fclose(file);
    }
    mtr_destroy(model);
    ttk_destroy(tokenizer);
    urn_destroy(random);
    return result;
}

static void p_main_usage(const char *program)
{
    fprintf(stderr,
            "usage:\n"
            "  %s train    <text_file> <model_file> [steps] [vocab_size]\n"
            "  %s generate <model_file> [prompt] [length] [temperature]\n",
            program, program);
}

int main(int argc, char **argv)
{
    // Hyperthreads share a core's arithmetic units, so one thread per
    // physical core is faster. OMP_NUM_THREADS still overrides this.
    if (getenv("OMP_NUM_THREADS") == NULL) {
        int core_count = p_main_physical_core_count();
        if (core_count > 0) {
            omp_set_num_threads(core_count);
        }
    }

    if (argc >= 4 && strcmp(argv[1], "train") == 0) {
        int steps = argc >= 5 ? atoi(argv[4]) : DEFAULT_TRAIN_STEPS;
        int vocab_size = argc >= 6 ? atoi(argv[5]) : DEFAULT_VOCAB_SIZE;
        if (steps <= 0) {
            steps = DEFAULT_TRAIN_STEPS;
        }
        if (vocab_size <= 0) {
            vocab_size = DEFAULT_VOCAB_SIZE;
        }
        return p_main_train(argv[2], argv[3], steps, vocab_size);
    }
    if (argc >= 3 && strcmp(argv[1], "generate") == 0) {
        const char *prompt = argc >= 4 ? argv[3] : "";
        int length = argc >= 5 ? atoi(argv[4]) : DEFAULT_GENERATE_LENGTH;
        float temperature = argc >= 6 ? strtof(argv[5], NULL) : DEFAULT_TEMPERATURE;
        if (length <= 0) {
            length = DEFAULT_GENERATE_LENGTH;
        }
        return p_main_generate(argv[2], prompt, length, temperature);
    }
    p_main_usage(argv[0]);
    return EXIT_FAILURE;
}

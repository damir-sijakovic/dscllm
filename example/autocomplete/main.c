// autocomplete - terminal editor with model based ghost text suggestions.
//
//   ./build/autocomplete train    <corpus_file> <model_file> [steps]
//   ./build/autocomplete edit     <model_file> [file]
//   ./build/autocomplete complete <model_file> [prefix]   (prefix from stdin if omitted)
//
// Editor keys: Tab accept suggestion, Right arrow accept one word, Esc hide,
// Ctrl-S save, Ctrl-Q quit.

#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "complete/complete_engine.h"
#include "editor/editor_buffer.h"
#include "editor/editor_terminal.h"
#include "model/model_transformer.h"
#include "text/text_dataset.h"
#include "text/text_tokenizer.h"
#include "util/util_random.h"

// Model and training settings, see bench numbers in README.md.
#define VOCAB_SIZE 1024
#define CONTEXT_LENGTH 256
#define EMBEDDING_SIZE 128
#define LAYER_COUNT 4
#define HEAD_COUNT 4
#define BATCH_SIZE 16
#define DEFAULT_TRAIN_STEPS 6000

#define LEARNING_RATE 1e-3f
#define MINIMUM_LEARNING_RATE 1e-4f
#define WARMUP_STEPS 200
#define ADAM_BETA1 0.9f
#define ADAM_BETA2 0.99f
#define ADAM_EPSILON 1e-8f
#define WEIGHT_DECAY 0.01f
#define GRADIENT_CLIP 1.0f

#define TOKENIZER_SAMPLE_BYTES (8 * 1024 * 1024)
#define VALIDATION_FRACTION 0.02f
#define VALIDATION_BATCHES 4
#define LOG_INTERVAL 50
#define CHECKPOINT_INTERVAL 500
#define RANDOM_SEED 1337
#define PI_VALUE 3.14159265358979323846f

#define SUGGESTION_CAPACITY 256
#define TAB_SPACES "    "
#define DEFAULT_FILE_NAME "scratch.h"

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static double p_main_seconds(void)
{
    struct timespec now;
    timespec_get(&now, TIME_UTC);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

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

static char *p_main_read_stdin(size_t *length)
{
    size_t capacity = 4096;
    size_t used = 0;
    char *buffer = malloc(capacity);
    while (buffer != NULL) {
        size_t count = fread(buffer + used, 1, capacity - used - 1, stdin);
        used += count;
        if (count == 0) {
            break;
        }
        if (used + 1 >= capacity) {
            capacity *= 2;
            char *grown = realloc(buffer, capacity);
            if (grown == NULL) {
                free(buffer);
                return NULL;
            }
            buffer = grown;
        }
    }
    if (buffer != NULL) {
        buffer[used] = '\0';
        *length = used;
    }
    return buffer;
}

// Counts CPUs that are the first hardware thread of their core (Linux sysfs).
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

// Prints text with \n and \t visible, for the training progress samples.
static void p_main_print_escaped(const char *text)
{
    for (const char *character = text; *character != '\0'; character++) {
        if (*character == '\n') {
            fputs("\\n", stdout);
        } else if (*character == '\t') {
            fputs("\\t", stdout);
        } else {
            putchar(*character);
        }
    }
}

// ---------------------------------------------------------------------------
// train
// ---------------------------------------------------------------------------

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

static bool p_main_save(const char *path, TextTokenizer *tokenizer, ModelTransformer *model)
{
    // Write to a temporary file first, so an editor using the model never
    // sees a half written file.
    char temporary[4096];
    snprintf(temporary, sizeof(temporary), "%s.part", path);
    FILE *file = fopen(temporary, "wb");
    if (file == NULL) {
        fprintf(stderr, "error: cannot open %s for writing\n", temporary);
        return false;
    }
    bool written = ttk_write(tokenizer, file) && mtr_write(model, file);
    if (fclose(file) != 0) {
        written = false;
    }
    if (!written || rename(temporary, path) != 0) {
        fprintf(stderr, "error: failed to write %s\n", path);
        return false;
    }
    return true;
}

static void p_main_show_samples(const char *model_path)
{
    static const char *prompts[] = {
        "#ifndef FOO_BAR_H\n",
        "#include <std",
        "typedef struct {\n    int width;\n    int ",
        "extern void *mallo",
        "#define MAX(a, b) "
    };
    CompleteEngine *engine = cen_create();
    if (engine == NULL || !cen_load(engine, model_path)) {
        cen_destroy(engine);
        return;
    }
    for (size_t i = 0; i < sizeof(prompts) / sizeof(prompts[0]); i++) {
        char suggestion[SUGGESTION_CAPACITY];
        cen_suggest(engine, prompts[i], strlen(prompts[i]), suggestion, sizeof(suggestion));
        printf("  ");
        p_main_print_escaped(prompts[i]);
        printf("\x1b[90m");
        p_main_print_escaped(suggestion);
        printf("\x1b[0m\n");
    }
    cen_destroy(engine);
}

static float p_main_evaluate(ModelTransformer *model, TextDataset *dataset, UtilRandom *random,
                             int *inputs, int *targets)
{
    float total = 0.0f;
    for (int i = 0; i < VALIDATION_BATCHES; i++) {
        if (!tds_next_batch(dataset, random, TSP_VALIDATION, BATCH_SIZE, CONTEXT_LENGTH, inputs, targets) ||
            !mtr_forward(model, inputs, targets, BATCH_SIZE, CONTEXT_LENGTH)) {
            return -1.0f;
        }
        total += mtr_get_loss(model);
    }
    return total / VALIDATION_BATCHES;
}

static int p_main_train(const char *corpus_path, const char *model_path, int total_steps)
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
    text = p_main_read_file(corpus_path, &text_length);
    if (text == NULL) {
        fprintf(stderr, "error: cannot read %s\n", corpus_path);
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

    // The tokenizer learns from a sample: merges barely change after a few
    // MB, and each merge costs one pass over the text.
    double start_time = p_main_seconds();
    size_t sample_length = text_length < TOKENIZER_SAMPLE_BYTES ? text_length : TOKENIZER_SAMPLE_BYTES;
    printf("training tokenizer on %zu bytes ...\n", sample_length);
    fflush(stdout);
    if (!ttk_build(tokenizer, text, sample_length, VOCAB_SIZE)) {
        fprintf(stderr, "error: %s\n", ttk_get_error(tokenizer)->error_message);
        goto cleanup;
    }
    printf("encoding %zu bytes ...\n", text_length);
    fflush(stdout);
    size_t token_count = ttk_encode(tokenizer, text, text_length, all_tokens);
    printf("tokenizer: %d tokens, text: %zu tokens (%.2f bytes per token), %.1fs\n",
           ttk_get_vocab_size(tokenizer), token_count, (double)text_length / (double)token_count,
           p_main_seconds() - start_time);
    free(text);
    text = NULL;

    if (!tds_set_tokens(dataset, all_tokens, token_count, VALIDATION_FRACTION)) {
        fprintf(stderr, "error: %s\n", tds_get_error(dataset)->error_message);
        goto cleanup;
    }
    free(all_tokens);
    all_tokens = NULL;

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
    printf("training for %d steps (%d tokens each), %d threads, checkpoint every %d steps\n\n",
           total_steps, BATCH_SIZE * CONTEXT_LENGTH, omp_get_max_threads(), CHECKPOINT_INTERVAL);

    start_time = p_main_seconds();
    float smoothed_loss = -1.0f;
    for (int step = 0; step < total_steps; step++) {
        float learning_rate = p_main_learning_rate(step, total_steps);
        if (!tds_next_batch(dataset, random, TSP_TRAIN, BATCH_SIZE, CONTEXT_LENGTH, inputs, targets) ||
            !mtr_forward(model, inputs, targets, BATCH_SIZE, CONTEXT_LENGTH)) {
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
        smoothed_loss = smoothed_loss < 0.0f ? loss : 0.95f * smoothed_loss + 0.05f * loss;
        bool last = step == total_steps - 1;

        if (step % LOG_INTERVAL == 0 || last) {
            double elapsed = p_main_seconds() - start_time;
            double remaining = step > 0 ? elapsed / step * (total_steps - step) : 0.0;
            printf("step %5d | loss %.4f | lr %.2e | grad norm %.3f | %5.0fs | %4.0f min left\n",
                   step, smoothed_loss, learning_rate, gradient_norm, elapsed, remaining / 60.0);
            fflush(stdout);
        }
        if ((step > 0 && step % CHECKPOINT_INTERVAL == 0) || last) {
            float validation_loss = p_main_evaluate(model, dataset, random, inputs, targets);
            if (!p_main_save(model_path, tokenizer, model)) {
                goto cleanup;
            }
            printf("validation loss %.4f, saved %s\n", validation_loss, model_path);
            p_main_show_samples(model_path);
            fflush(stdout);
        }
    }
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

// ---------------------------------------------------------------------------
// complete
// ---------------------------------------------------------------------------

static int p_main_complete(const char *model_path, const char *prefix_argument)
{
    CompleteEngine *engine = cen_create();
    if (engine == NULL || !cen_load(engine, model_path)) {
        fprintf(stderr, "error: %s\n", engine != NULL ? cen_get_error(engine)->error_message : "out of memory");
        cen_destroy(engine);
        return EXIT_FAILURE;
    }

    size_t prefix_length = 0;
    char *prefix = NULL;
    if (prefix_argument != NULL) {
        prefix_length = strlen(prefix_argument);
        prefix = malloc(prefix_length + 1);
        if (prefix != NULL) {
            memcpy(prefix, prefix_argument, prefix_length + 1);
        }
    } else {
        prefix = p_main_read_stdin(&prefix_length);
    }
    if (prefix == NULL) {
        fprintf(stderr, "error: out of memory\n");
        cen_destroy(engine);
        return EXIT_FAILURE;
    }

    char suggestion[SUGGESTION_CAPACITY];
    cen_suggest(engine, prefix, prefix_length, suggestion, sizeof(suggestion));
    printf("%s\n", suggestion);

    free(prefix);
    cen_destroy(engine);
    return EXIT_SUCCESS;
}

// ---------------------------------------------------------------------------
// edit
// ---------------------------------------------------------------------------

typedef struct {
    EditorBuffer *p_buffer;
    EditorTerminal *p_terminal;
    CompleteEngine *p_engine;
    const char *p_path;
    char p_suggestion[SUGGESTION_CAPACITY];
    size_t p_suggestion_length;
    double p_suggestion_milliseconds;
    bool p_suggestion_hidden;
    bool p_quit_pending;
    char p_status[256];
    int p_top_line;
} MainEditor;

static void p_main_update_suggestion(MainEditor *editor)
{
    editor->p_suggestion[0] = '\0';
    editor->p_suggestion_length = 0;
    if (editor->p_suggestion_hidden || !ebf_cursor_at_line_end(editor->p_buffer)) {
        return;
    }
    double start = p_main_seconds();
    editor->p_suggestion_length = cen_suggest(editor->p_engine, ebf_get_text(editor->p_buffer),
                                              ebf_get_cursor(editor->p_buffer), editor->p_suggestion,
                                              sizeof(editor->p_suggestion));
    editor->p_suggestion_milliseconds = (p_main_seconds() - start) * 1000.0;
}

static void p_main_render(MainEditor *editor)
{
    EditorTerminal *terminal = editor->p_terminal;
    EditorBuffer *buffer = editor->p_buffer;
    int rows = 0;
    int columns = 0;
    etm_get_size(terminal, &rows, &columns);
    int text_rows = rows > 1 ? rows - 1 : 1;

    int cursor_line = ebf_get_cursor_line(buffer);
    int cursor_column = ebf_get_cursor_column(buffer);
    if (cursor_line < editor->p_top_line) {
        editor->p_top_line = cursor_line;
    }
    if (cursor_line >= editor->p_top_line + text_rows) {
        editor->p_top_line = cursor_line - text_rows + 1;
    }

    etm_write_string(terminal, "\x1b[?25l\x1b[H");
    const char *text = ebf_get_text(buffer);
    size_t length = ebf_get_length(buffer);
    int line_count = ebf_get_line_count(buffer);
    size_t position = ebf_get_line_start(buffer, editor->p_top_line);

    for (int row = 0; row < text_rows; row++) {
        int line = editor->p_top_line + row;
        if (line < line_count) {
            size_t line_end = position;
            while (line_end < length && text[line_end] != '\n') {
                line_end++;
            }
            size_t visible = line_end - position;
            if (visible > (size_t)columns) {
                visible = (size_t)columns;
            }
            etm_write(terminal, text + position, visible);

            if (line == cursor_line && editor->p_suggestion_length > 0 && visible < (size_t)columns) {
                size_t room = (size_t)columns - visible;
                size_t shown = editor->p_suggestion_length < room ? editor->p_suggestion_length : room;
                etm_write_string(terminal, "\x1b[90m");
                etm_write(terminal, editor->p_suggestion, shown);
                etm_write_string(terminal, "\x1b[0m");
            }
            position = line_end < length ? line_end + 1 : length;
        } else {
            etm_write_string(terminal, "\x1b[90m~\x1b[0m");
        }
        etm_write_string(terminal, "\x1b[K\r\n");
    }

    char status[512];
    int status_length = snprintf(status, sizeof(status), " %s%s | %d:%d | suggestion %.1f ms | %s",
                                 editor->p_path, ebf_is_modified(buffer) ? " [+]" : "", cursor_line + 1,
                                 cursor_column + 1, editor->p_suggestion_milliseconds,
                                 editor->p_status[0] != '\0' ? editor->p_status
                                                             : "Tab accept, Right word, Esc hide, ^S save, ^Q quit");
    if (status_length > columns) {
        status_length = columns;
    }
    etm_write_string(terminal, "\x1b[7m");
    etm_write(terminal, status, (size_t)status_length);
    for (int i = status_length; i < columns; i++) {
        etm_write(terminal, " ", 1);
    }
    etm_write_string(terminal, "\x1b[0m");

    char position_code[64];
    int screen_column = cursor_column < columns ? cursor_column : columns - 1;
    snprintf(position_code, sizeof(position_code), "\x1b[%d;%dH\x1b[?25h", cursor_line - editor->p_top_line + 1,
             screen_column + 1);
    etm_write_string(terminal, position_code);
    etm_flush(terminal);
}

// Length of the first word of the suggestion: leading spaces plus one run of
// word characters, or one symbol.
static size_t p_main_first_word_length(const char *suggestion, size_t length)
{
    size_t position = 0;
    while (position < length && suggestion[position] == ' ') {
        position++;
    }
    if (position < length) {
        char character = suggestion[position];
        bool word = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
                    (character >= '0' && character <= '9') || character == '_';
        position++;
        while (word && position < length) {
            character = suggestion[position];
            if (!((character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
                  (character >= '0' && character <= '9') || character == '_')) {
                break;
            }
            position++;
        }
    }
    return position;
}

// Returns false when the editor should quit.
static bool p_main_handle_key(MainEditor *editor, int key)
{
    EditorBuffer *buffer = editor->p_buffer;
    int rows = 0;
    int columns = 0;
    etm_get_size(editor->p_terminal, &rows, &columns);

    bool quit_pending = editor->p_quit_pending;
    editor->p_quit_pending = false;
    editor->p_suggestion_hidden = false;
    editor->p_status[0] = '\0';

    switch (key) {
    case ETM_CONTROL('q'):
        if (ebf_is_modified(buffer) && !quit_pending) {
            snprintf(editor->p_status, sizeof(editor->p_status), "unsaved changes, ^Q again to quit");
            editor->p_quit_pending = true;
            return true;
        }
        return false;
    case ETM_CONTROL('s'):
        if (ebf_save(buffer, editor->p_path)) {
            snprintf(editor->p_status, sizeof(editor->p_status), "saved %s", editor->p_path);
        } else {
            snprintf(editor->p_status, sizeof(editor->p_status), "%s", ebf_get_error(buffer)->error_message);
        }
        return true;
    case '\t':
        if (editor->p_suggestion_length > 0) {
            ebf_insert(buffer, editor->p_suggestion, editor->p_suggestion_length);
        } else {
            ebf_insert(buffer, TAB_SPACES, strlen(TAB_SPACES));
        }
        return true;
    case '\r': {
        int indent = ebf_get_indent(buffer);
        int column = ebf_get_cursor_column(buffer);
        ebf_insert(buffer, "\n", 1);
        for (int i = 0; i < indent && i < column; i++) {
            ebf_insert(buffer, " ", 1);
        }
        return true;
    }
    case 127:
    case ETM_CONTROL('h'):
        ebf_delete_backward(buffer);
        return true;
    case ETK_DELETE:
        ebf_delete_forward(buffer);
        return true;
    case ETK_ARROW_RIGHT:
        if (editor->p_suggestion_length > 0 && ebf_cursor_at_line_end(buffer)) {
            ebf_insert(buffer, editor->p_suggestion,
                       p_main_first_word_length(editor->p_suggestion, editor->p_suggestion_length));
        } else {
            ebf_move_right(buffer);
        }
        return true;
    case ETK_ARROW_LEFT:
        ebf_move_left(buffer);
        return true;
    case ETK_ARROW_UP:
        ebf_move_up(buffer);
        return true;
    case ETK_ARROW_DOWN:
        ebf_move_down(buffer);
        return true;
    case ETK_HOME:
        ebf_move_line_start(buffer);
        return true;
    case ETK_END:
        ebf_move_line_end(buffer);
        return true;
    case ETK_PAGE_UP:
        for (int i = 0; i < rows - 1; i++) {
            ebf_move_up(buffer);
        }
        return true;
    case ETK_PAGE_DOWN:
        for (int i = 0; i < rows - 1; i++) {
            ebf_move_down(buffer);
        }
        return true;
    case ETK_ESCAPE:
        editor->p_suggestion_hidden = true;
        return true;
    default:
        if (key >= 32 && key < 127) {
            char character = (char)key;
            ebf_insert(buffer, &character, 1);
        }
        return true;
    }
}

static int p_main_edit(const char *model_path, const char *file_path)
{
    int result = EXIT_FAILURE;
    MainEditor editor;
    memset(&editor, 0, sizeof(editor));
    editor.p_path = file_path != NULL ? file_path : DEFAULT_FILE_NAME;
    editor.p_buffer = ebf_create();
    editor.p_engine = cen_create();
    editor.p_terminal = etm_create();
    if (editor.p_buffer == NULL || editor.p_engine == NULL || editor.p_terminal == NULL) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }
    if (!cen_load(editor.p_engine, model_path)) {
        fprintf(stderr, "error: %s\n", cen_get_error(editor.p_engine)->error_message);
        goto cleanup;
    }
    if (file_path != NULL) {
        FILE *existing = fopen(file_path, "rb");
        if (existing != NULL) {
            fclose(existing);
            if (!ebf_load(editor.p_buffer, file_path)) {
                fprintf(stderr, "error: %s\n", ebf_get_error(editor.p_buffer)->error_message);
                goto cleanup;
            }
        }
    }
    if (!etm_enable_raw(editor.p_terminal)) {
        fprintf(stderr, "error: %s\n", etm_get_error(editor.p_terminal)->error_message);
        goto cleanup;
    }

    bool running = true;
    while (running) {
        p_main_update_suggestion(&editor);
        p_main_render(&editor);
        running = p_main_handle_key(&editor, etm_read_key(editor.p_terminal));
    }
    result = EXIT_SUCCESS;

cleanup:
    etm_destroy(editor.p_terminal);
    cen_destroy(editor.p_engine);
    ebf_destroy(editor.p_buffer);
    return result;
}

// ---------------------------------------------------------------------------

static void p_main_usage(const char *program)
{
    fprintf(stderr,
            "usage:\n"
            "  %s train    <corpus_file> <model_file> [steps]\n"
            "  %s edit     <model_file> [file]\n"
            "  %s complete <model_file> [prefix]   (prefix from stdin if omitted)\n",
            program, program, program);
}

int main(int argc, char **argv)
{
    if (getenv("OMP_NUM_THREADS") == NULL) {
        int core_count = p_main_physical_core_count();
        if (core_count > 0) {
            omp_set_num_threads(core_count);
        }
    }

    if (argc >= 4 && strcmp(argv[1], "train") == 0) {
        int steps = argc >= 5 ? atoi(argv[4]) : DEFAULT_TRAIN_STEPS;
        return p_main_train(argv[2], argv[3], steps > 0 ? steps : DEFAULT_TRAIN_STEPS);
    }
    if (argc >= 3 && strcmp(argv[1], "edit") == 0) {
        return p_main_edit(argv[2], argc >= 4 ? argv[3] : NULL);
    }
    if (argc >= 3 && strcmp(argv[1], "complete") == 0) {
        return p_main_complete(argv[2], argc >= 4 ? argv[3] : NULL);
    }
    p_main_usage(argv[0]);
    return EXIT_FAILURE;
}

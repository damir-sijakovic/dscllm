#include "text/text_tokenizer.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TTK_BYTE_COUNT 256
#define TTK_FILE_MAGIC 0x54435344 // "DSCT"
#define TTK_FILE_VERSION 1
#define TTK_INITIAL_BYTES_CAPACITY 4096

struct TextTokenizer {
    int p_vocab_size;
    int p_base_count;
    int p_byte_to_token[TTK_BYTE_COUNT];

    // Merge tokens: token = left + right. Valid for tokens >= p_base_count.
    int p_merge_left[TTK_MAX_VOCAB_SIZE];
    int p_merge_right[TTK_MAX_VOCAB_SIZE];

    // Bytes of every token, stored back to back in p_bytes.
    size_t p_token_offset[TTK_MAX_VOCAB_SIZE];
    size_t p_token_length[TTK_MAX_VOCAB_SIZE];
    unsigned char p_token_first[TTK_MAX_VOCAB_SIZE];
    unsigned char p_token_last[TTK_MAX_VOCAB_SIZE];
    bool p_token_all_space[TTK_MAX_VOCAB_SIZE];   // only spaces / tabs
    bool p_token_all_newline[TTK_MAX_VOCAB_SIZE]; // only newlines
    bool p_token_has_newline[TTK_MAX_VOCAB_SIZE];
    char *p_bytes;
    size_t p_bytes_length;
    size_t p_bytes_capacity;

    TextTokenizerErrorMessage p_error;
};

static void p_ttk_reset(TextTokenizer *handle)
{
    handle->p_vocab_size = 0;
    handle->p_base_count = 0;
    handle->p_bytes_length = 0;
    for (int i = 0; i < TTK_BYTE_COUNT; i++) {
        handle->p_byte_to_token[i] = -1;
    }
}

typedef enum {
    TBC_SPACE = 0,  // space, tab
    TBC_NEWLINE,    // \n, \r
    TBC_WORD,       // letters, digits, _ and UTF-8 bytes
    TBC_SYMBOL,     // punctuation and everything else
    TBC_END
} TextTokenizerByteClass;

static TextTokenizerByteClass p_ttk_byte_class(unsigned char byte)
{
    if (byte == ' ' || byte == '\t') {
        return TBC_SPACE;
    }
    if (byte == '\n' || byte == '\r') {
        return TBC_NEWLINE;
    }
    if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9') ||
        byte == '_' || byte >= 0x80) {
        return TBC_WORD;
    }
    return TBC_SYMBOL;
}

static void p_ttk_set_flags(TextTokenizer *handle, int token)
{
    const unsigned char *bytes = (const unsigned char *)handle->p_bytes + handle->p_token_offset[token];
    size_t length = handle->p_token_length[token];
    bool all_space = true;
    bool all_newline = true;
    bool has_newline = false;
    for (size_t i = 0; i < length; i++) {
        TextTokenizerByteClass byte_class = p_ttk_byte_class(bytes[i]);
        all_space = all_space && byte_class == TBC_SPACE;
        all_newline = all_newline && byte_class == TBC_NEWLINE;
        has_newline = has_newline || byte_class == TBC_NEWLINE;
    }
    handle->p_token_first[token] = bytes[0];
    handle->p_token_last[token] = bytes[length - 1];
    handle->p_token_all_space[token] = all_space;
    handle->p_token_all_newline[token] = all_newline;
    handle->p_token_has_newline[token] = has_newline;
}

// Keeps tokens inside word boundaries, like GPT-2 style tokenizers:
// a token is an optional leading space plus one word or one symbol run,
// or a run of spaces, or a run of newlines. Without this, repeated text
// would merge into tokens that span whole sentences.
static bool p_ttk_can_merge(const TextTokenizer *handle, int left, int right)
{
    bool left_newline = handle->p_token_has_newline[left];
    bool right_newline = handle->p_token_has_newline[right];
    if (left_newline || right_newline) {
        return handle->p_token_all_newline[left] && handle->p_token_all_newline[right];
    }

    TextTokenizerByteClass right_first = p_ttk_byte_class(handle->p_token_first[right]);
    if (handle->p_token_all_space[left]) {
        // Spaces join more spaces, or lead into a word / symbol.
        return true;
    }
    if (right_first == TBC_SPACE) {
        // A space starts a new word.
        return false;
    }
    return p_ttk_byte_class(handle->p_token_last[left]) == right_first;
}

static bool p_ttk_reserve_bytes(TextTokenizer *handle, size_t extra)
{
    size_t needed = handle->p_bytes_length + extra;
    if (needed <= handle->p_bytes_capacity) {
        return true;
    }
    size_t capacity = handle->p_bytes_capacity > 0 ? handle->p_bytes_capacity : TTK_INITIAL_BYTES_CAPACITY;
    while (capacity < needed) {
        capacity *= 2;
    }
    char *bytes = realloc(handle->p_bytes, capacity);
    if (bytes == NULL) {
        ttk_set_error(handle, TTE_OUT_OF_MEMORY, "out of memory growing the vocabulary");
        return false;
    }
    handle->p_bytes = bytes;
    handle->p_bytes_capacity = capacity;
    return true;
}

static bool p_ttk_add_base(TextTokenizer *handle, unsigned char byte)
{
    if (!p_ttk_reserve_bytes(handle, 1)) {
        return false;
    }
    int token = handle->p_vocab_size;
    handle->p_token_offset[token] = handle->p_bytes_length;
    handle->p_token_length[token] = 1;
    handle->p_bytes[handle->p_bytes_length] = (char)byte;
    handle->p_bytes_length++;
    handle->p_byte_to_token[byte] = token;
    p_ttk_set_flags(handle, token);
    handle->p_vocab_size++;
    handle->p_base_count++;
    return true;
}

static bool p_ttk_add_merge(TextTokenizer *handle, int left, int right)
{
    size_t left_length = handle->p_token_length[left];
    size_t right_length = handle->p_token_length[right];
    if (!p_ttk_reserve_bytes(handle, left_length + right_length)) {
        return false;
    }
    int token = handle->p_vocab_size;
    char *destination = handle->p_bytes + handle->p_bytes_length;
    memcpy(destination, handle->p_bytes + handle->p_token_offset[left], left_length);
    memcpy(destination + left_length, handle->p_bytes + handle->p_token_offset[right], right_length);
    handle->p_token_offset[token] = handle->p_bytes_length;
    handle->p_token_length[token] = left_length + right_length;
    handle->p_bytes_length += left_length + right_length;
    handle->p_merge_left[token] = left;
    handle->p_merge_right[token] = right;
    p_ttk_set_flags(handle, token);
    handle->p_vocab_size++;
    return true;
}

// Replaces every (left, right) pair with merged, in place. Returns the new count.
static size_t p_ttk_apply_merge(int *tokens, size_t count, int left, int right, int merged)
{
    size_t write = 0;
    for (size_t read = 0; read < count; read++) {
        if (read + 1 < count && tokens[read] == left && tokens[read + 1] == right) {
            tokens[write] = merged;
            read++;
        } else {
            tokens[write] = tokens[read];
        }
        write++;
    }
    return write;
}

static size_t p_ttk_encode_bytes(const TextTokenizer *handle, const char *text, size_t length, int *tokens)
{
    size_t count = 0;
    for (size_t i = 0; i < length; i++) {
        int token = handle->p_byte_to_token[(unsigned char)text[i]];
        if (token >= 0) {
            tokens[count] = token;
            count++;
        }
    }
    return count;
}

TextTokenizer *ttk_create(void)
{
    TextTokenizer *handle = calloc(1, sizeof(TextTokenizer));
    if (handle == NULL) {
        return NULL;
    }
    p_ttk_reset(handle);
    return handle;
}

void ttk_destroy(TextTokenizer *handle)
{
    if (handle == NULL) {
        return;
    }
    free(handle->p_bytes);
    free(handle);
}

bool ttk_build(TextTokenizer *handle, const char *text, size_t length, int vocab_size)
{
    if (text == NULL || length == 0) {
        ttk_set_error(handle, TTE_EMPTY_TEXT, "cannot build vocabulary from empty text");
        return false;
    }
    if (vocab_size < 1 || vocab_size > TTK_MAX_VOCAB_SIZE) {
        ttk_set_error(handle, TTE_INVALID_ARGUMENT, "vocab_size must be 1 - TTK_MAX_VOCAB_SIZE");
        return false;
    }

    p_ttk_reset(handle);
    bool seen[TTK_BYTE_COUNT] = { false };
    for (size_t i = 0; i < length; i++) {
        seen[(unsigned char)text[i]] = true;
    }
    for (int i = 0; i < TTK_BYTE_COUNT; i++) {
        if (seen[i] && !p_ttk_add_base(handle, (unsigned char)i)) {
            return false;
        }
    }
    if (vocab_size <= handle->p_base_count) {
        ttk_set_error(handle, TTE_NONE, "");
        return true;
    }

    int *tokens = malloc(length * sizeof(int));
    uint32_t *pair_counts = calloc((size_t)vocab_size * (size_t)vocab_size, sizeof(uint32_t));
    if (tokens == NULL || pair_counts == NULL) {
        free(tokens);
        free(pair_counts);
        ttk_set_error(handle, TTE_OUT_OF_MEMORY, "out of memory training the tokenizer");
        return false;
    }
    size_t count = p_ttk_encode_bytes(handle, text, length, tokens);

    bool result = true;
    while (handle->p_vocab_size < vocab_size) {
        // Count neighbouring pairs, pick the most frequent (first seen wins
        // ties), then clear only the entries that were used.
        for (size_t i = 0; i + 1 < count; i++) {
            if (p_ttk_can_merge(handle, tokens[i], tokens[i + 1])) {
                pair_counts[(size_t)tokens[i] * vocab_size + tokens[i + 1]]++;
            }
        }
        uint32_t best_count = 0;
        int best_left = 0;
        int best_right = 0;
        for (size_t i = 0; i + 1 < count; i++) {
            uint32_t pair_count = pair_counts[(size_t)tokens[i] * vocab_size + tokens[i + 1]];
            if (pair_count > best_count) {
                best_count = pair_count;
                best_left = tokens[i];
                best_right = tokens[i + 1];
            }
        }
        for (size_t i = 0; i + 1 < count; i++) {
            pair_counts[(size_t)tokens[i] * vocab_size + tokens[i + 1]] = 0;
        }

        if (best_count < 2) {
            break;
        }
        int merged = handle->p_vocab_size;
        if (!p_ttk_add_merge(handle, best_left, best_right)) {
            result = false;
            break;
        }
        count = p_ttk_apply_merge(tokens, count, best_left, best_right, merged);
    }

    free(tokens);
    free(pair_counts);
    if (result) {
        ttk_set_error(handle, TTE_NONE, "");
    }
    return result;
}

int ttk_get_vocab_size(const TextTokenizer *handle)
{
    return handle->p_vocab_size;
}

int ttk_get_base_count(const TextTokenizer *handle)
{
    return handle->p_base_count;
}

size_t ttk_encode(const TextTokenizer *handle, const char *text, size_t length, int *tokens)
{
    // Applying the merges in the order they were learned gives exactly the
    // tokens training produced.
    size_t count = p_ttk_encode_bytes(handle, text, length, tokens);
    for (int token = handle->p_base_count; token < handle->p_vocab_size && count > 1; token++) {
        count = p_ttk_apply_merge(tokens, count, handle->p_merge_left[token], handle->p_merge_right[token],
                                  token);
    }
    return count;
}

const char *ttk_decode(const TextTokenizer *handle, int token, size_t *length)
{
    if (token < 0 || token >= handle->p_vocab_size) {
        *length = 1;
        return "?";
    }
    *length = handle->p_token_length[token];
    return handle->p_bytes + handle->p_token_offset[token];
}

bool ttk_write(TextTokenizer *handle, FILE *file)
{
    int header[3] = { TTK_FILE_MAGIC, TTK_FILE_VERSION, handle->p_base_count };
    bool written = fwrite(header, sizeof(int), 3, file) == 3;
    for (int i = 0; written && i < handle->p_base_count; i++) {
        unsigned char byte = (unsigned char)handle->p_bytes[handle->p_token_offset[i]];
        written = fwrite(&byte, 1, 1, file) == 1;
    }
    int merge_count = handle->p_vocab_size - handle->p_base_count;
    written = written && fwrite(&merge_count, sizeof(int), 1, file) == 1;
    for (int token = handle->p_base_count; written && token < handle->p_vocab_size; token++) {
        int pair[2] = { handle->p_merge_left[token], handle->p_merge_right[token] };
        written = fwrite(pair, sizeof(int), 2, file) == 2;
    }
    if (!written) {
        ttk_set_error(handle, TTE_IO, "failed to write vocabulary");
    }
    return written;
}

bool ttk_read(TextTokenizer *handle, FILE *file)
{
    int header[3];
    if (fread(header, sizeof(int), 3, file) != 3) {
        ttk_set_error(handle, TTE_IO, "failed to read vocabulary header");
        return false;
    }
    if (header[0] != TTK_FILE_MAGIC || header[1] != TTK_FILE_VERSION ||
        header[2] < 1 || header[2] > TTK_BYTE_COUNT) {
        ttk_set_error(handle, TTE_BAD_FORMAT, "not a dscllm vocabulary (or an older version)");
        return false;
    }

    p_ttk_reset(handle);
    int base_count = header[2];
    for (int i = 0; i < base_count; i++) {
        unsigned char byte = 0;
        if (fread(&byte, 1, 1, file) != 1) {
            ttk_set_error(handle, TTE_IO, "failed to read vocabulary bytes");
            return false;
        }
        if (handle->p_byte_to_token[byte] >= 0) {
            ttk_set_error(handle, TTE_BAD_FORMAT, "duplicate byte in vocabulary");
            return false;
        }
        if (!p_ttk_add_base(handle, byte)) {
            return false;
        }
    }

    int merge_count = 0;
    if (fread(&merge_count, sizeof(int), 1, file) != 1) {
        ttk_set_error(handle, TTE_IO, "failed to read merge count");
        return false;
    }
    if (merge_count < 0 || merge_count > TTK_MAX_VOCAB_SIZE - base_count) {
        ttk_set_error(handle, TTE_BAD_FORMAT, "invalid merge count");
        return false;
    }
    for (int i = 0; i < merge_count; i++) {
        int pair[2];
        if (fread(pair, sizeof(int), 2, file) != 2) {
            ttk_set_error(handle, TTE_IO, "failed to read merges");
            return false;
        }
        if (pair[0] < 0 || pair[0] >= handle->p_vocab_size || pair[1] < 0 || pair[1] >= handle->p_vocab_size) {
            ttk_set_error(handle, TTE_BAD_FORMAT, "merge refers to an unknown token");
            return false;
        }
        if (!p_ttk_add_merge(handle, pair[0], pair[1])) {
            return false;
        }
    }
    ttk_set_error(handle, TTE_NONE, "");
    return true;
}

const TextTokenizerErrorMessage *ttk_get_error(const TextTokenizer *handle)
{
    return &handle->p_error;
}

TextTokenizerErrorType ttk_get_error_code(const TextTokenizer *handle)
{
    return handle->p_error.error_code;
}

void ttk_set_error(TextTokenizer *handle, TextTokenizerErrorType code, const char *message)
{
    handle->p_error.error_code = code;
    snprintf(handle->p_error.error_message, sizeof(handle->p_error.error_message), "%s", message);
}

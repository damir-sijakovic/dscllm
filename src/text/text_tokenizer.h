#ifndef TEXT_TEXT_TOKENIZER_H
#define TEXT_TEXT_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

// Byte pair encoding (BPE) tokenizer.
//
// Every distinct byte in the training text is a base token. Then the most
// frequent pair of neighbouring tokens is merged into a new token, again and
// again, until the vocabulary has the requested size. Common words and word
// pieces end up as single tokens, so the model sees more text per context.
typedef struct TextTokenizer TextTokenizer;

#define TTK_MAX_VOCAB_SIZE 2048

typedef enum {
    TTE_NONE = 0,
    TTE_EMPTY_TEXT,
    TTE_INVALID_ARGUMENT,
    TTE_OUT_OF_MEMORY,
    TTE_IO,
    TTE_BAD_FORMAT,
    TTE_END
} TextTokenizerErrorType;

typedef struct {
    TextTokenizerErrorType error_code;
    char error_message[256];
} TextTokenizerErrorMessage;

TextTokenizer *ttk_create(void);
void ttk_destroy(TextTokenizer *handle);

// Learns the vocabulary from text. vocab_size is the target size, at most
// TTK_MAX_VOCAB_SIZE. A vocab_size at or below the number of distinct bytes
// gives a plain character level tokenizer. Merging stops early when no pair
// appears at least twice.
bool ttk_build(TextTokenizer *handle, const char *text, size_t length, int vocab_size);

int ttk_get_vocab_size(const TextTokenizer *handle);

// Number of base (single byte) tokens. Tokens above it are merges.
int ttk_get_base_count(const TextTokenizer *handle);

// Writes at most length tokens into tokens. Bytes missing from the vocabulary
// are skipped. Returns the number of tokens written.
size_t ttk_encode(const TextTokenizer *handle, const char *text, size_t length, int *tokens);

// Returns the bytes of token (not NUL terminated) and stores their count in
// length. The pointer is owned by the handle. An invalid token gives "?".
const char *ttk_decode(const TextTokenizer *handle, int token, size_t *length);

bool ttk_write(TextTokenizer *handle, FILE *file);
bool ttk_read(TextTokenizer *handle, FILE *file);

const TextTokenizerErrorMessage *ttk_get_error(const TextTokenizer *handle);
TextTokenizerErrorType ttk_get_error_code(const TextTokenizer *handle);
void ttk_set_error(TextTokenizer *handle, TextTokenizerErrorType code, const char *message);

#endif // TEXT_TEXT_TOKENIZER_H

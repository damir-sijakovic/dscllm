#include "complete/complete_engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model/model_transformer.h"
#include "text/text_tokenizer.h"

// The model only sees text from a line start ("anchor") to the cursor. The
// anchor stays put while that text is shorter than CEN_MAX_WINDOW_BYTES, so
// the tokens only change at the end and the model's cache is reused between
// keystrokes. When it grows too long, a new anchor is picked about
// CEN_TARGET_WINDOW_BYTES before the cursor.
#define CEN_MAX_WINDOW_BYTES 500
#define CEN_TARGET_WINDOW_BYTES 250
#define CEN_MAX_TOKENS 24
#define CEN_MAX_HEALED_TOKENS 4
#define CEN_MAX_REQUIRED_BYTES 64
#define CEN_MAX_TOKEN_BUFFER (CEN_MAX_WINDOW_BYTES + CEN_MAX_TOKENS + CEN_MAX_HEALED_TOKENS + 1)

struct CompleteEngine {
    TextTokenizer *p_tokenizer;
    ModelTransformer *p_model;
    int p_tokens[CEN_MAX_TOKEN_BUFFER];
    size_t p_anchor;
    CompleteEngineErrorMessage p_error;
};

CompleteEngine *cen_create(void)
{
    return calloc(1, sizeof(CompleteEngine));
}

void cen_destroy(CompleteEngine *handle)
{
    if (handle == NULL) {
        return;
    }
    ttk_destroy(handle->p_tokenizer);
    mtr_destroy(handle->p_model);
    free(handle);
}

bool cen_load(CompleteEngine *handle, const char *model_path)
{
    FILE *file = fopen(model_path, "rb");
    if (file == NULL) {
        char message[256];
        snprintf(message, sizeof(message), "cannot open %s", model_path);
        cen_set_error(handle, CEE_IO, message);
        return false;
    }

    bool result = false;
    TextTokenizer *tokenizer = ttk_create();
    ModelTransformer *model = NULL;
    ModelTransformerConfiguration configuration;

    if (tokenizer == NULL) {
        cen_set_error(handle, CEE_OUT_OF_MEMORY, "out of memory");
    } else if (!ttk_read(tokenizer, file)) {
        cen_set_error(handle, CEE_BAD_FORMAT, ttk_get_error(tokenizer)->error_message);
    } else if (!mtr_read_configuration(file, &configuration) ||
               configuration.vocab_size != ttk_get_vocab_size(tokenizer)) {
        cen_set_error(handle, CEE_BAD_FORMAT, "not a dscllm model file");
    } else if ((model = mtr_create(&configuration)) == NULL) {
        cen_set_error(handle, CEE_BAD_FORMAT, "invalid model configuration");
    } else if (!mtr_read_parameters(model, file)) {
        cen_set_error(handle, CEE_IO, mtr_get_error(model)->error_message);
    } else {
        result = true;
    }
    fclose(file);

    if (!result) {
        ttk_destroy(tokenizer);
        mtr_destroy(model);
        return false;
    }
    ttk_destroy(handle->p_tokenizer);
    mtr_destroy(handle->p_model);
    handle->p_tokenizer = tokenizer;
    handle->p_model = model;
    handle->p_anchor = 0;
    cen_set_error(handle, CEE_NONE, "");
    return true;
}

static bool p_cen_is_line_start(const char *text, size_t position)
{
    return position == 0 || text[position - 1] == '\n';
}

static size_t p_cen_pick_anchor(CompleteEngine *handle, const char *prefix, size_t prefix_length)
{
    size_t anchor = handle->p_anchor;
    if (anchor <= prefix_length && prefix_length - anchor <= CEN_MAX_WINDOW_BYTES &&
        p_cen_is_line_start(prefix, anchor)) {
        return anchor;
    }
    anchor = prefix_length > CEN_TARGET_WINDOW_BYTES ? prefix_length - CEN_TARGET_WINDOW_BYTES : 0;
    while (anchor < prefix_length && !p_cen_is_line_start(prefix, anchor)) {
        anchor++;
    }
    if (prefix_length - anchor > CEN_MAX_WINDOW_BYTES) {
        // One very long line: no line start close enough, cut inside it.
        anchor = prefix_length - CEN_TARGET_WINDOW_BYTES;
    }
    handle->p_anchor = anchor;
    return anchor;
}

static bool p_cen_is_word_byte(char byte)
{
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9') ||
           byte == '_' || (unsigned char)byte >= 0x80;
}

static bool p_cen_starts_with(const char *bytes, size_t length, const char *start, size_t start_length)
{
    return length >= start_length && memcmp(bytes, start, start_length) == 0;
}

size_t cen_suggest(CompleteEngine *handle, const char *prefix, size_t prefix_length,
                   char *suggestion, size_t capacity)
{
    if (capacity == 0) {
        return 0;
    }
    suggestion[0] = '\0';
    if (handle->p_model == NULL) {
        cen_set_error(handle, CEE_INVALID_STATE, "no model loaded");
        return 0;
    }

    size_t anchor = p_cen_pick_anchor(handle, prefix, prefix_length);
    int count = (int)ttk_encode(handle->p_tokenizer, prefix + anchor, prefix_length - anchor, handle->p_tokens);

    // Token healing: the text before the cursor may end inside a word
    // ("mallo"), which the tokenizer splits in a way the model never saw in
    // training ("m" "all" "o"). Back up over the tokens of that word and
    // make the next predictions reproduce those bytes first: each token must
    // either start with the remaining bytes, or be a prefix of them.
    char required[CEN_MAX_REQUIRED_BYTES];
    size_t required_length = 0;
    int healed = 0;
    while (count >= 2 && healed < CEN_MAX_HEALED_TOKENS) {
        size_t token_length = 0;
        const char *bytes = ttk_decode(handle->p_tokenizer, handle->p_tokens[count - 1], &token_length);
        if (token_length == 0 || token_length + required_length > sizeof(required)) {
            break;
        }
        // Earlier tokens are only taken while still inside the same word.
        if (healed > 0 && (!p_cen_is_word_byte(bytes[token_length - 1]) || !p_cen_is_word_byte(required[0]))) {
            break;
        }
        memmove(required + token_length, required, required_length);
        memcpy(required, bytes, token_length);
        required_length += token_length;
        count--;
        healed++;
        if (!p_cen_is_word_byte(bytes[0])) {
            break; // this token starts the word (" mal")
        }
    }
    if (count == 0) {
        // Empty window (start of file): begin from a newline token if any.
        count = (int)ttk_encode(handle->p_tokenizer, "\n", 1, handle->p_tokens);
        if (count == 0) {
            return 0;
        }
    }

    int vocab_size = ttk_get_vocab_size(handle->p_tokenizer);
    size_t consumed = 0;
    size_t length = 0;
    for (int step = 0; step < CEN_MAX_TOKENS + healed && count < CEN_MAX_TOKEN_BUFFER; step++) {
        const float *logits = mtr_predict(handle->p_model, handle->p_tokens, count);
        if (logits == NULL) {
            cen_set_error(handle, CEE_INVALID_STATE, mtr_get_error(handle->p_model)->error_message);
            break;
        }

        const char *remaining = required + consumed;
        size_t remaining_length = required_length - consumed;
        int best = -1;
        for (int token = 0; token < vocab_size; token++) {
            if (remaining_length > 0) {
                size_t token_length = 0;
                const char *bytes = ttk_decode(handle->p_tokenizer, token, &token_length);
                bool covers = p_cen_starts_with(bytes, token_length, remaining, remaining_length);
                bool part = token_length > 0 && token_length < remaining_length &&
                            memcmp(bytes, remaining, token_length) == 0;
                if (!covers && !part) {
                    continue;
                }
            }
            if (best < 0 || logits[token] > logits[best]) {
                best = token;
            }
        }
        if (best < 0) {
            break;
        }

        size_t token_length = 0;
        const char *bytes = ttk_decode(handle->p_tokenizer, best, &token_length);
        handle->p_tokens[count] = best;
        count++;
        if (remaining_length > 0) {
            if (token_length < remaining_length) {
                consumed += token_length; // still rebuilding typed text
                continue;
            }
            // The typed part is already on screen, keep only what is new.
            bytes += remaining_length;
            token_length -= remaining_length;
            consumed = required_length;
        }

        bool stop = false;
        for (size_t i = 0; i < token_length; i++) {
            if (bytes[i] == '\n' || bytes[i] == '\r' || length + 1 >= capacity) {
                stop = true;
                break;
            }
            suggestion[length] = bytes[i];
            length++;
        }
        suggestion[length] = '\0';

        // A statement, block start or block end finishes the suggestion.
        char last = length > 0 ? suggestion[length - 1] : '\0';
        if (stop || last == ';' || last == '{' || (last == '}' && length > 1)) {
            break;
        }
    }

    // Trailing spaces are noise in a suggestion.
    while (length > 0 && suggestion[length - 1] == ' ') {
        length--;
        suggestion[length] = '\0';
    }
    return length;
}

const CompleteEngineErrorMessage *cen_get_error(const CompleteEngine *handle)
{
    return &handle->p_error;
}

CompleteEngineErrorType cen_get_error_code(const CompleteEngine *handle)
{
    return handle->p_error.error_code;
}

void cen_set_error(CompleteEngine *handle, CompleteEngineErrorType code, const char *message)
{
    handle->p_error.error_code = code;
    snprintf(handle->p_error.error_message, sizeof(handle->p_error.error_message), "%s", message);
}

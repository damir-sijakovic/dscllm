#ifndef COMPLETE_COMPLETE_ENGINE_H
#define COMPLETE_COMPLETE_ENGINE_H

#include <stdbool.h>
#include <stddef.h>

// Turns "text before the cursor" into a suggestion for the rest of the line,
// using a dscllm model file (tokenizer + transformer).
typedef struct CompleteEngine CompleteEngine;

typedef enum {
    CEE_NONE = 0,
    CEE_OUT_OF_MEMORY,
    CEE_IO,
    CEE_BAD_FORMAT,
    CEE_INVALID_STATE,
    CEE_END
} CompleteEngineErrorType;

typedef struct {
    CompleteEngineErrorType error_code;
    char error_message[256];
} CompleteEngineErrorMessage;

CompleteEngine *cen_create(void);
void cen_destroy(CompleteEngine *handle);

bool cen_load(CompleteEngine *handle, const char *model_path);

// Suggests text that continues prefix (all text before the cursor) up to the
// end of the line. Writes a NUL terminated string of at most capacity - 1
// bytes into suggestion and returns its length. 0 means no suggestion.
size_t cen_suggest(CompleteEngine *handle, const char *prefix, size_t prefix_length,
                   char *suggestion, size_t capacity);

const CompleteEngineErrorMessage *cen_get_error(const CompleteEngine *handle);
CompleteEngineErrorType cen_get_error_code(const CompleteEngine *handle);
void cen_set_error(CompleteEngine *handle, CompleteEngineErrorType code, const char *message);

#endif // COMPLETE_COMPLETE_ENGINE_H

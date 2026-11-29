#ifndef EDITOR_EDITOR_BUFFER_H
#define EDITOR_EDITOR_BUFFER_H

#include <stdbool.h>
#include <stddef.h>

// Text being edited plus a cursor (a byte offset). Lines end with '\n'.
typedef struct EditorBuffer EditorBuffer;

typedef enum {
    EBE_NONE = 0,
    EBE_OUT_OF_MEMORY,
    EBE_IO,
    EBE_END
} EditorBufferErrorType;

typedef struct {
    EditorBufferErrorType error_code;
    char error_message[256];
} EditorBufferErrorMessage;

EditorBuffer *ebf_create(void);
void ebf_destroy(EditorBuffer *handle);

// Replaces the text with the file. Tabs become 4 spaces.
bool ebf_load(EditorBuffer *handle, const char *path);
bool ebf_save(EditorBuffer *handle, const char *path);

bool ebf_insert(EditorBuffer *handle, const char *text, size_t length);
void ebf_delete_backward(EditorBuffer *handle);
void ebf_delete_forward(EditorBuffer *handle);

void ebf_move_left(EditorBuffer *handle);
void ebf_move_right(EditorBuffer *handle);
void ebf_move_up(EditorBuffer *handle);
void ebf_move_down(EditorBuffer *handle);
void ebf_move_line_start(EditorBuffer *handle);
void ebf_move_line_end(EditorBuffer *handle);

const char *ebf_get_text(const EditorBuffer *handle);
size_t ebf_get_length(const EditorBuffer *handle);
size_t ebf_get_cursor(const EditorBuffer *handle);
bool ebf_is_modified(const EditorBuffer *handle);

// Zero based line and column (in bytes) of the cursor.
int ebf_get_cursor_line(const EditorBuffer *handle);
int ebf_get_cursor_column(const EditorBuffer *handle);

// Byte offset where line starts, or the text length past the last line.
size_t ebf_get_line_start(const EditorBuffer *handle, int line);
int ebf_get_line_count(const EditorBuffer *handle);

// True when the cursor is at the end of its line (before '\n' or the end).
bool ebf_cursor_at_line_end(const EditorBuffer *handle);

// Leading spaces of the cursor's line.
int ebf_get_indent(const EditorBuffer *handle);

const EditorBufferErrorMessage *ebf_get_error(const EditorBuffer *handle);
EditorBufferErrorType ebf_get_error_code(const EditorBuffer *handle);
void ebf_set_error(EditorBuffer *handle, EditorBufferErrorType code, const char *message);

#endif // EDITOR_EDITOR_BUFFER_H

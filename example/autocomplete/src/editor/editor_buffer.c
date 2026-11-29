#include "editor/editor_buffer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EBF_INITIAL_CAPACITY 4096
#define EBF_TAB_WIDTH 4

struct EditorBuffer {
    char *p_text;      // always NUL terminated
    size_t p_length;
    size_t p_capacity;
    size_t p_cursor;
    size_t p_goal_column; // column kept while moving up / down
    bool p_modified;
    EditorBufferErrorMessage p_error;
};

static bool p_ebf_reserve(EditorBuffer *handle, size_t extra)
{
    size_t needed = handle->p_length + extra + 1;
    if (needed <= handle->p_capacity) {
        return true;
    }
    size_t capacity = handle->p_capacity > 0 ? handle->p_capacity : EBF_INITIAL_CAPACITY;
    while (capacity < needed) {
        capacity *= 2;
    }
    char *text = realloc(handle->p_text, capacity);
    if (text == NULL) {
        ebf_set_error(handle, EBE_OUT_OF_MEMORY, "out of memory");
        return false;
    }
    handle->p_text = text;
    handle->p_capacity = capacity;
    return true;
}

static size_t p_ebf_line_start_of(const EditorBuffer *handle, size_t position)
{
    while (position > 0 && handle->p_text[position - 1] != '\n') {
        position--;
    }
    return position;
}

static size_t p_ebf_line_end_of(const EditorBuffer *handle, size_t position)
{
    while (position < handle->p_length && handle->p_text[position] != '\n') {
        position++;
    }
    return position;
}

static void p_ebf_update_goal(EditorBuffer *handle)
{
    handle->p_goal_column = handle->p_cursor - p_ebf_line_start_of(handle, handle->p_cursor);
}

EditorBuffer *ebf_create(void)
{
    EditorBuffer *handle = calloc(1, sizeof(EditorBuffer));
    if (handle == NULL) {
        return NULL;
    }
    if (!p_ebf_reserve(handle, 0)) {
        free(handle);
        return NULL;
    }
    handle->p_text[0] = '\0';
    return handle;
}

void ebf_destroy(EditorBuffer *handle)
{
    if (handle == NULL) {
        return;
    }
    free(handle->p_text);
    free(handle);
}

bool ebf_load(EditorBuffer *handle, const char *path)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        char message[256];
        snprintf(message, sizeof(message), "cannot open %s", path);
        ebf_set_error(handle, EBE_IO, message);
        return false;
    }
    handle->p_length = 0;
    handle->p_cursor = 0;
    int character;
    while ((character = fgetc(file)) != EOF) {
        if (character == '\r') {
            continue;
        }
        int repeat = character == '\t' ? EBF_TAB_WIDTH : 1;
        if (!p_ebf_reserve(handle, (size_t)repeat)) {
            fclose(file);
            return false;
        }
        for (int i = 0; i < repeat; i++) {
            handle->p_text[handle->p_length] = character == '\t' ? ' ' : (char)character;
            handle->p_length++;
        }
    }
    fclose(file);
    handle->p_text[handle->p_length] = '\0';
    handle->p_modified = false;
    handle->p_goal_column = 0;
    return true;
}

bool ebf_save(EditorBuffer *handle, const char *path)
{
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        char message[256];
        snprintf(message, sizeof(message), "cannot write %s", path);
        ebf_set_error(handle, EBE_IO, message);
        return false;
    }
    bool written = fwrite(handle->p_text, 1, handle->p_length, file) == handle->p_length;
    if (fclose(file) != 0) {
        written = false;
    }
    if (!written) {
        ebf_set_error(handle, EBE_IO, "write failed");
        return false;
    }
    handle->p_modified = false;
    return true;
}

bool ebf_insert(EditorBuffer *handle, const char *text, size_t length)
{
    if (length == 0) {
        return true;
    }
    if (!p_ebf_reserve(handle, length)) {
        return false;
    }
    memmove(handle->p_text + handle->p_cursor + length, handle->p_text + handle->p_cursor,
            handle->p_length - handle->p_cursor + 1);
    memcpy(handle->p_text + handle->p_cursor, text, length);
    handle->p_length += length;
    handle->p_cursor += length;
    handle->p_modified = true;
    p_ebf_update_goal(handle);
    return true;
}

void ebf_delete_backward(EditorBuffer *handle)
{
    if (handle->p_cursor == 0) {
        return;
    }
    handle->p_cursor--;
    ebf_delete_forward(handle);
}

void ebf_delete_forward(EditorBuffer *handle)
{
    if (handle->p_cursor >= handle->p_length) {
        return;
    }
    memmove(handle->p_text + handle->p_cursor, handle->p_text + handle->p_cursor + 1,
            handle->p_length - handle->p_cursor);
    handle->p_length--;
    handle->p_modified = true;
    p_ebf_update_goal(handle);
}

void ebf_move_left(EditorBuffer *handle)
{
    if (handle->p_cursor > 0) {
        handle->p_cursor--;
    }
    p_ebf_update_goal(handle);
}

void ebf_move_right(EditorBuffer *handle)
{
    if (handle->p_cursor < handle->p_length) {
        handle->p_cursor++;
    }
    p_ebf_update_goal(handle);
}

void ebf_move_up(EditorBuffer *handle)
{
    size_t line_start = p_ebf_line_start_of(handle, handle->p_cursor);
    if (line_start == 0) {
        return;
    }
    size_t previous_start = p_ebf_line_start_of(handle, line_start - 1);
    size_t previous_length = line_start - 1 - previous_start;
    size_t column = handle->p_goal_column < previous_length ? handle->p_goal_column : previous_length;
    handle->p_cursor = previous_start + column;
}

void ebf_move_down(EditorBuffer *handle)
{
    size_t line_end = p_ebf_line_end_of(handle, handle->p_cursor);
    if (line_end >= handle->p_length) {
        return;
    }
    size_t next_start = line_end + 1;
    size_t next_length = p_ebf_line_end_of(handle, next_start) - next_start;
    size_t column = handle->p_goal_column < next_length ? handle->p_goal_column : next_length;
    handle->p_cursor = next_start + column;
}

void ebf_move_line_start(EditorBuffer *handle)
{
    handle->p_cursor = p_ebf_line_start_of(handle, handle->p_cursor);
    p_ebf_update_goal(handle);
}

void ebf_move_line_end(EditorBuffer *handle)
{
    handle->p_cursor = p_ebf_line_end_of(handle, handle->p_cursor);
    p_ebf_update_goal(handle);
}

const char *ebf_get_text(const EditorBuffer *handle)
{
    return handle->p_text;
}

size_t ebf_get_length(const EditorBuffer *handle)
{
    return handle->p_length;
}

size_t ebf_get_cursor(const EditorBuffer *handle)
{
    return handle->p_cursor;
}

bool ebf_is_modified(const EditorBuffer *handle)
{
    return handle->p_modified;
}

int ebf_get_cursor_line(const EditorBuffer *handle)
{
    int line = 0;
    for (size_t i = 0; i < handle->p_cursor; i++) {
        if (handle->p_text[i] == '\n') {
            line++;
        }
    }
    return line;
}

int ebf_get_cursor_column(const EditorBuffer *handle)
{
    return (int)(handle->p_cursor - p_ebf_line_start_of(handle, handle->p_cursor));
}

size_t ebf_get_line_start(const EditorBuffer *handle, int line)
{
    size_t position = 0;
    for (int i = 0; i < line; i++) {
        position = p_ebf_line_end_of(handle, position);
        if (position >= handle->p_length) {
            return handle->p_length;
        }
        position++;
    }
    return position;
}

int ebf_get_line_count(const EditorBuffer *handle)
{
    int count = 1;
    for (size_t i = 0; i < handle->p_length; i++) {
        if (handle->p_text[i] == '\n') {
            count++;
        }
    }
    return count;
}

bool ebf_cursor_at_line_end(const EditorBuffer *handle)
{
    return handle->p_cursor == handle->p_length || handle->p_text[handle->p_cursor] == '\n';
}

int ebf_get_indent(const EditorBuffer *handle)
{
    size_t position = p_ebf_line_start_of(handle, handle->p_cursor);
    int indent = 0;
    while (position + (size_t)indent < handle->p_length && handle->p_text[position + (size_t)indent] == ' ') {
        indent++;
    }
    return indent;
}

const EditorBufferErrorMessage *ebf_get_error(const EditorBuffer *handle)
{
    return &handle->p_error;
}

EditorBufferErrorType ebf_get_error_code(const EditorBuffer *handle)
{
    return handle->p_error.error_code;
}

void ebf_set_error(EditorBuffer *handle, EditorBufferErrorType code, const char *message)
{
    handle->p_error.error_code = code;
    snprintf(handle->p_error.error_message, sizeof(handle->p_error.error_message), "%s", message);
}

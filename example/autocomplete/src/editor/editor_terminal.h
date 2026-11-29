#ifndef EDITOR_EDITOR_TERMINAL_H
#define EDITOR_EDITOR_TERMINAL_H

#include <stdbool.h>
#include <stddef.h>

// Linux terminal in raw mode: key presses one at a time, buffered output
// written with ANSI escape codes.
typedef struct EditorTerminal EditorTerminal;

// Keys that are not plain bytes. Plain keys are returned as their byte value.
typedef enum {
    ETK_NONE = 0,
    ETK_ARROW_LEFT = 1000,
    ETK_ARROW_RIGHT,
    ETK_ARROW_UP,
    ETK_ARROW_DOWN,
    ETK_HOME,
    ETK_END,
    ETK_DELETE,
    ETK_PAGE_UP,
    ETK_PAGE_DOWN,
    ETK_ESCAPE,
    ETK_END_OF_KEYS
} EditorTerminalKey;

#define ETM_CONTROL(key) ((key) & 0x1f)

typedef enum {
    ETE_NONE = 0,
    ETE_NOT_A_TERMINAL,
    ETE_OUT_OF_MEMORY,
    ETE_END
} EditorTerminalErrorType;

typedef struct {
    EditorTerminalErrorType error_code;
    char error_message[256];
} EditorTerminalErrorMessage;

EditorTerminal *etm_create(void);

// Restores the terminal if raw mode is still on.
void etm_destroy(EditorTerminal *handle);

bool etm_enable_raw(EditorTerminal *handle);
void etm_disable_raw(EditorTerminal *handle);

// Blocks until a key arrives. Returns a byte value or an EditorTerminalKey.
int etm_read_key(EditorTerminal *handle);

void etm_get_size(EditorTerminal *handle, int *rows, int *columns);

// Output is collected and written in one go by etm_flush, so the screen
// does not flicker.
void etm_write(EditorTerminal *handle, const char *text, size_t length);
void etm_write_string(EditorTerminal *handle, const char *text);
void etm_flush(EditorTerminal *handle);

const EditorTerminalErrorMessage *etm_get_error(const EditorTerminal *handle);
EditorTerminalErrorType etm_get_error_code(const EditorTerminal *handle);
void etm_set_error(EditorTerminal *handle, EditorTerminalErrorType code, const char *message);

#endif // EDITOR_EDITOR_TERMINAL_H

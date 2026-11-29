#define _POSIX_C_SOURCE 200809L

#include "editor/editor_terminal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#define ETM_INITIAL_CAPACITY 65536

struct EditorTerminal {
    struct termios p_original;
    bool p_raw;
    char *p_output;
    size_t p_output_length;
    size_t p_output_capacity;
    EditorTerminalErrorMessage p_error;
};

EditorTerminal *etm_create(void)
{
    EditorTerminal *handle = calloc(1, sizeof(EditorTerminal));
    if (handle == NULL) {
        return NULL;
    }
    handle->p_output = malloc(ETM_INITIAL_CAPACITY);
    if (handle->p_output == NULL) {
        free(handle);
        return NULL;
    }
    handle->p_output_capacity = ETM_INITIAL_CAPACITY;
    return handle;
}

void etm_destroy(EditorTerminal *handle)
{
    if (handle == NULL) {
        return;
    }
    etm_disable_raw(handle);
    free(handle->p_output);
    free(handle);
}

bool etm_enable_raw(EditorTerminal *handle)
{
    if (!isatty(STDIN_FILENO) || tcgetattr(STDIN_FILENO, &handle->p_original) != 0) {
        etm_set_error(handle, ETE_NOT_A_TERMINAL, "standard input is not a terminal");
        return false;
    }
    struct termios raw = handle->p_original;
    raw.c_iflag &= ~(tcflag_t)(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_oflag &= ~(tcflag_t)(OPOST);
    raw.c_cflag |= (tcflag_t)(CS8);
    raw.c_lflag &= ~(tcflag_t)(ECHO | ICANON | IEXTEN | ISIG);
    // read() returns after 0.1 s even without input, used for escape keys.
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 1;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) != 0) {
        etm_set_error(handle, ETE_NOT_A_TERMINAL, "cannot switch the terminal to raw mode");
        return false;
    }
    handle->p_raw = true;
    // Alternate screen, so the shell content comes back on exit.
    etm_write_string(handle, "\x1b[?1049h");
    etm_flush(handle);
    return true;
}

void etm_disable_raw(EditorTerminal *handle)
{
    if (!handle->p_raw) {
        return;
    }
    etm_write_string(handle, "\x1b[0m\x1b[?25h\x1b[?1049l");
    etm_flush(handle);
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &handle->p_original);
    handle->p_raw = false;
}

static int p_etm_read_byte(void)
{
    unsigned char byte = 0;
    ssize_t count = read(STDIN_FILENO, &byte, 1);
    return count == 1 ? byte : -1;
}

int etm_read_key(EditorTerminal *handle)
{
    (void)handle;
    int byte = -1;
    while (byte < 0) {
        byte = p_etm_read_byte();
    }
    if (byte != 0x1b) {
        return byte;
    }

    // Escape sequences: ESC [ A, ESC [ 3 ~, ESC O H, ...
    int first = p_etm_read_byte();
    if (first < 0) {
        return ETK_ESCAPE;
    }
    int second = p_etm_read_byte();
    if (second < 0) {
        return ETK_ESCAPE;
    }
    if (first == '[' && second >= '0' && second <= '9') {
        int third = p_etm_read_byte();
        if (third != '~') {
            return ETK_ESCAPE;
        }
        switch (second) {
        case '1':
        case '7':
            return ETK_HOME;
        case '3':
            return ETK_DELETE;
        case '4':
        case '8':
            return ETK_END;
        case '5':
            return ETK_PAGE_UP;
        case '6':
            return ETK_PAGE_DOWN;
        default:
            return ETK_ESCAPE;
        }
    }
    if (first == '[' || first == 'O') {
        switch (second) {
        case 'A':
            return ETK_ARROW_UP;
        case 'B':
            return ETK_ARROW_DOWN;
        case 'C':
            return ETK_ARROW_RIGHT;
        case 'D':
            return ETK_ARROW_LEFT;
        case 'H':
            return ETK_HOME;
        case 'F':
            return ETK_END;
        default:
            return ETK_ESCAPE;
        }
    }
    return ETK_ESCAPE;
}

void etm_get_size(EditorTerminal *handle, int *rows, int *columns)
{
    (void)handle;
    struct winsize size;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) == 0 && size.ws_row > 0 && size.ws_col > 0) {
        *rows = size.ws_row;
        *columns = size.ws_col;
    } else {
        *rows = 24;
        *columns = 80;
    }
}

void etm_write(EditorTerminal *handle, const char *text, size_t length)
{
    if (handle->p_output_length + length > handle->p_output_capacity) {
        size_t capacity = handle->p_output_capacity;
        while (capacity < handle->p_output_length + length) {
            capacity *= 2;
        }
        char *output = realloc(handle->p_output, capacity);
        if (output == NULL) {
            etm_set_error(handle, ETE_OUT_OF_MEMORY, "out of memory");
            return;
        }
        handle->p_output = output;
        handle->p_output_capacity = capacity;
    }
    memcpy(handle->p_output + handle->p_output_length, text, length);
    handle->p_output_length += length;
}

void etm_write_string(EditorTerminal *handle, const char *text)
{
    etm_write(handle, text, strlen(text));
}

void etm_flush(EditorTerminal *handle)
{
    size_t written = 0;
    while (written < handle->p_output_length) {
        ssize_t count = write(STDOUT_FILENO, handle->p_output + written, handle->p_output_length - written);
        if (count <= 0) {
            break;
        }
        written += (size_t)count;
    }
    handle->p_output_length = 0;
}

const EditorTerminalErrorMessage *etm_get_error(const EditorTerminal *handle)
{
    return &handle->p_error;
}

EditorTerminalErrorType etm_get_error_code(const EditorTerminal *handle)
{
    return handle->p_error.error_code;
}

void etm_set_error(EditorTerminal *handle, EditorTerminalErrorType code, const char *message)
{
    handle->p_error.error_code = code;
    snprintf(handle->p_error.error_message, sizeof(handle->p_error.error_message), "%s", message);
}

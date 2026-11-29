# autocomplete

A small terminal editor that suggests the rest of the line as gray ghost text,
using a dscllm model trained on the C headers in `/usr/include`.

## Build

```bash
./build.sh          # builds ../../ (libdscllm) first, then build/autocomplete
./build.sh debug    # AddressSanitizer
```

## Train

```bash
./prepare_corpus.sh data/corpus.txt          # ~3 s, ~40 MB of C headers
./build/autocomplete train data/corpus.txt data/headers.bin 6000
```

`prepare_corpus.sh` keeps only C headers under 100 KB (skips C++ and giant
generated tables), drops duplicate files and strips leading licence comments.

Training settings are the `#define`s at the top of `main.c`:
4 layers, 128 channels, 4 heads, context 256 tokens, vocabulary 1024
(~0.96M parameters). On a 6 core Ryzen 5 5600G one step (16 x 256 tokens)
takes ~0.27 s, so 6000 steps take ~27 minutes. Memory use is ~0.5 GB.

A checkpoint is written every 500 steps, so the editor can use the model
while training continues. Each checkpoint prints sample completions.

## Edit

```bash
./build/autocomplete edit data/headers.bin my_header.h
```

| Key | Action |
|---|---|
| Tab | accept the whole suggestion (inserts 4 spaces if there is none) |
| Right arrow | accept the next word of the suggestion |
| Esc | hide the suggestion until the next key |
| Ctrl-S | save |
| Ctrl-Q | quit (twice with unsaved changes) |

Suggestions appear when the cursor is at the end of a line. They stop at the
end of the line, after `;`, `{` or `}`, or after 24 tokens.

## Use from scripts or other editors

```bash
./build/autocomplete complete data/headers.bin '#include <std'
printf 'typedef struct {\n    int x;\n    int ' | ./build/autocomplete complete data/headers.bin
```

Prints the suggested rest of the line. The prefix is all text before the cursor.

## How it works

- `CompleteEngine` (`src/complete/`) loads the model and turns "text before
  the cursor" into a suggestion: greedy prediction with `mtr_predict`.
- **Token healing**: when the cursor is inside a word (`mallo`), the tokens of
  that word are removed and the next predictions must reproduce those bytes
  first. Without it the model sees word splits it never saw in training.
- **Stable window**: the model reads from a fixed line start up to the cursor
  (up to ~500 bytes, about 230 tokens of C, inside the 256 token context), so
  between keystrokes only the end of the token list changes and the model's
  key / value cache is reused. Editing near the cursor only recomputes the
  last few tokens.
- `EditorBuffer` and `EditorTerminal` (`src/editor/`) are a minimal editor:
  raw terminal mode with termios, ANSI escape codes, no ncurses.

## Limits

- Trained on headers only: good at guards, includes, typedefs, prototypes and
  macros, weak inside function bodies. Add `.c` files to the corpus for that.
- The model invents plausible names. Suggestions look right, they are not
  checked against real APIs.
- Byte based columns: UTF-8 text displays fine but the cursor may be off on
  lines with multi byte characters. Lines wider than the terminal are cut.

## Prefixes

| Struct / Enum | Prefix |
|---|---|
| `CompleteEngine` | `cen_` |
| `CompleteEngineErrorType` | `CEE_` |
| `EditorBuffer` | `ebf_` |
| `EditorBufferErrorType` | `EBE_` |
| `EditorTerminal` | `etm_` |
| `EditorTerminalKey` | `ETK_` |
| `EditorTerminalErrorType` | `ETE_` |

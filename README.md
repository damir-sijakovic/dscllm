![](logo.png "LOGO")

# dscllm

A tiny GPT style language model in plain C (dependencies: libm, OpenMP).
BPE tokenizer, decoder-only transformer, hand written backward pass, AdamW
optimizer, key / value cache for generation. Follows `DS_CODING_STYLE.md`.
API reference: open `docs.html` in a browser.

## Build

```bash
./build.sh          # optimized
./build.sh debug    # -O0 + AddressSanitizer
```

Output:

```
build/libdscllm.a     static library
build/libdscllm.so    shared library
build/include/        public headers
build/dscllm          command line program (linked against libdscllm.a)
```

Using the library from another program:

```bash
gcc -fopenmp -I dscllm/build/include my_program.c dscllm/build/libdscllm.a -lm
```

```c
#include "text/text_tokenizer.h"
#include "model/model_transformer.h"
```

The optimized build uses `-march=native`, so the libraries only run on CPUs
like the one that built them. Remove that flag to build portable libraries.

## Use

```bash
./build/dscllm train resources/input.txt model.bin [steps] [vocab_size]
./build/dscllm generate model.bin "The fox" 300 0.8
```

Keep `model.bin` outside `build/`: `build.sh` deletes that directory.

`vocab_size` (default 512) is the BPE tokenizer size. Common words become one
token, so the model sees about 3-4x more text per context. `vocab_size 1`
gives a character level model. Generation length is in tokens.

Threads: one per physical CPU core by default. Override with
`OMP_NUM_THREADS=n`.

Train on any plain text file. A few MB is needed for the model to generalise.
On the small bundled text it memorises (training loss goes to ~0.05 while
validation loss climbs), which is only useful to check that everything works.

Model size and training settings are the `#define`s at the top of `main.c`.
The default is 2 layers, 4 heads, 64 channels, context 64, vocabulary 512
(~135k parameters). 1000 steps take about 10 seconds on 6 cores.

## Layout

```
main.c                      command line: train / generate
src/util/util_random.*      xorshift random generator
src/text/text_tokenizer.*   BPE tokenizer: train, encode / decode, save / load
src/text/text_dataset.*     train / validation split, random batches
src/model/model_transformer.*  transformer: forward, backward, AdamW, cached sampling, checkpoint
example/autocomplete/          terminal editor with ghost text completion, trained on /usr/include
```

Checkpoint file: tokenizer (magic, version, bytes, merges), then model header
(magic, version, configuration), then all parameters as raw floats.

## Prefixes

| Struct / Enum | Prefix |
|---|---|
| `UtilRandom` | `urn_` |
| `TextTokenizer` | `ttk_` |
| `TextTokenizerErrorType` | `TTE_` |
| `TextTokenizerByteClass` (private) | `TBC_` |
| `TextDataset` | `tds_` |
| `TextDatasetSplitType` | `TSP_` |
| `TextDatasetErrorType` | `TDE_` |
| `ModelTransformer` | `mtr_` |
| `ModelTransformerErrorType` | `MTE_` |

## Author

Damir Sijakovic

## License

BSD 3-Clause, see `LICENSE`.

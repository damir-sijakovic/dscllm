#!/bin/bash
set -e

# Builds the dscllm library (../../) first, then the autocomplete example.
#
# ./build.sh          optimized build
# ./build.sh debug    -O0 + AddressSanitizer (library too)
cd "$(dirname "$0")"
(cd ../.. && ./build.sh "$1" > /dev/null)

LIBRARY=../../build
if [ "$1" == "debug" ]; then
    CFLAGS="-std=c11 -g -O0 -fsanitize=address -fno-omit-frame-pointer -fopenmp -Wall -Wextra -Wno-unused -I./src -I$LIBRARY/include"
else
    CFLAGS="-std=c11 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra -Wno-unused -I./src -I$LIBRARY/include"
fi

rm -rf build || true
mkdir -p ./build

gcc $CFLAGS -c ./src/complete/complete_engine.c   -o ./build/complete_engine.o
gcc $CFLAGS -c ./src/editor/editor_buffer.c       -o ./build/editor_buffer.o
gcc $CFLAGS -c ./src/editor/editor_terminal.c     -o ./build/editor_terminal.o
gcc $CFLAGS -c ./main.c                           -o ./build/main.o

gcc $CFLAGS \
    ./build/complete_engine.o \
    ./build/editor_buffer.o \
    ./build/editor_terminal.o \
    ./build/main.o \
    $LIBRARY/libdscllm.a \
    -o ./build/autocomplete \
    -lm

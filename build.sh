#!/bin/bash
set -e

# ./build.sh          optimized build (training is slow without it)
# ./build.sh debug    -O0 + AddressSanitizer
#
# Output:
#   build/libdscllm.a     static library
#   build/libdscllm.so    shared library
#   build/include/        public headers (compile with -I build/include)
#   build/dscllm          command line program, linked against libdscllm.a
if [ "$1" == "debug" ]; then
    CFLAGS="-std=c11 -g -O0 -fsanitize=address -fno-omit-frame-pointer -fopenmp -Wall -Wextra -Wno-unused -I./src"
else
    CFLAGS="-std=c11 -O3 -march=native -ffast-math -fopenmp -Wall -Wextra -Wno-unused -I./src"
fi

rm -rf build || true
mkdir -p ./build ./build/resources ./build/include/util ./build/include/text ./build/include/model
cp -r ./resources/* ./build/resources

# Library objects (-fPIC so the same objects work for the shared library).
gcc $CFLAGS -fPIC -c ./src/util/util_random.c          -o ./build/util_random.o
gcc $CFLAGS -fPIC -c ./src/text/text_tokenizer.c       -o ./build/text_tokenizer.o
gcc $CFLAGS -fPIC -c ./src/text/text_dataset.c         -o ./build/text_dataset.o
gcc $CFLAGS -fPIC -c ./src/model/model_transformer.c   -o ./build/model_transformer.o

ar rcs ./build/libdscllm.a \
    ./build/util_random.o \
    ./build/text_tokenizer.o \
    ./build/text_dataset.o \
    ./build/model_transformer.o

gcc $CFLAGS -shared \
    ./build/util_random.o \
    ./build/text_tokenizer.o \
    ./build/text_dataset.o \
    ./build/model_transformer.o \
    -o ./build/libdscllm.so \
    -lm

cp ./src/util/util_random.h          ./build/include/util/
cp ./src/text/text_tokenizer.h       ./build/include/text/
cp ./src/text/text_dataset.h         ./build/include/text/
cp ./src/model/model_transformer.h   ./build/include/model/

# Command line program.
gcc $CFLAGS -c ./main.c -o ./build/main.o

gcc $CFLAGS \
    ./build/main.o \
    ./build/libdscllm.a \
    -o ./build/dscllm \
    -lm

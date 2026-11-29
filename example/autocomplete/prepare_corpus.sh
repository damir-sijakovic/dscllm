#!/bin/bash
set -e

# Collects C headers from /usr/include into one training text.
#
#   ./prepare_corpus.sh [output_file] [max_megabytes]
#
# - only *.h files under 100 KB (skips huge generated tables)
# - skips C++ headers (namespace, template, class, ::)
# - drops exact duplicate files
# - strips leading licence comment blocks, which repeat thousands of times
# - files are ordered by checksum, which mixes the libraries together

OUTPUT=${1:-corpus.txt}
MAX_MEGABYTES=${2:-40}
SOURCE=/usr/include
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

echo "scanning $SOURCE ..."
find "$SOURCE" -type f -name '*.h' -size -100k -print0 > "$WORK/all.list"

# C++ headers out.
xargs -0 grep -lZE '^[[:space:]]*(namespace|template|class)[[:space:]<]|::' < "$WORK/all.list" \
    > "$WORK/cpp.list" || true
tr '\0' '\n' < "$WORK/all.list" | sort > "$WORK/all.txt"
tr '\0' '\n' < "$WORK/cpp.list" | sort > "$WORK/cpp.txt"
comm -23 "$WORK/all.txt" "$WORK/cpp.txt" > "$WORK/c.txt"

# Duplicates out, order by checksum.
tr '\n' '\0' < "$WORK/c.txt" | xargs -0 md5sum | sort | awk '!seen[$1]++ { print substr($0, 35) }' \
    > "$WORK/unique.txt"

echo "$(wc -l < "$WORK/all.txt") headers, $(wc -l < "$WORK/cpp.txt") C++, $(wc -l < "$WORK/unique.txt") unique C"

# Strip the leading licence block of each file, separate files with a blank line.
tr '\n' '\0' < "$WORK/unique.txt" | xargs -0 awk '
    FNR == 1 {
        if (NR > 1) {
            flush_header()
            printf "\n\n"
        }
        state = "start"
        header = ""
    }
    function flush_header() {
        if (state == "comment" && header !~ /[Cc]opyright|[Ll]icen[cs]e|GNU|SPDX|WITHOUT ANY WARRANTY/) {
            printf "%s", header
        }
        state = "body"
        header = ""
    }
    state == "start" && /^[[:space:]]*$/ { next }
    state == "start" && /^[[:space:]]*\/\// && /SPDX|[Cc]opyright|[Ll]icen[cs]e/ { next }
    state == "start" && /^[[:space:]]*\/\*/ {
        state = "comment"
        header = $0 "\n"
        if ($0 ~ /\*\//) {
            flush_header()
        }
        next
    }
    state == "comment" {
        header = header $0 "\n"
        if ($0 ~ /\*\//) {
            flush_header()
        }
        next
    }
    state == "start" { state = "body" }
    { print }
    END { flush_header() }
' | head -c "$((MAX_MEGABYTES * 1024 * 1024))" > "$OUTPUT"

echo "wrote $OUTPUT: $(du -h "$OUTPUT" | cut -f1)"

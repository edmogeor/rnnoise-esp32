#!/bin/sh
# usage: test/run.sh path/to/rnnoise-v0.1.1 [noisy.raw...]   (48 kHz mono s16le)
# Without recordings it makes its own test signals.
set -e
ref=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
for f in denoise rnn rnn_data pitch celt_lpc kiss_fft; do
    ${CC:-cc} -O2 -w -I"$ref/include" -I"$ref/src" -c "$ref/src/$f.c" -o "$tmp/$f.o"
done
ld -r -o "$tmp/ref.o" "$tmp"/*.o
objcopy --prefix-symbols=ref_ "$tmp/ref.o"
# prefixing also renames libc imports, so undo those
nm -u "$tmp/ref.o" | awk '{print $2, substr($2, 5)}' > "$tmp/libc"
objcopy --redefine-syms="$tmp/libc" "$tmp/ref.o"
${CC:-cc} -O2 -g -Wall -Wextra ${SAN--fsanitize=address,undefined} -I"$here/../src" \
    "$here/compare.c" "$here/../src/rnnoise.c" "$tmp/ref.o" -lm -o "$tmp/compare"
if [ $# = 0 ]; then
    python3 "$here/signals.py" "$tmp"
    set -- "$tmp"/*.raw
fi
# one job per file, build is shared
printf '%s\n' "$@" | xargs -P 4 -I{} sh -c \
    'r=$("$1" "$2" 2>&1); c=$?; echo "$(basename "$2"): $r"; exit $c' _ "$tmp/compare" {}

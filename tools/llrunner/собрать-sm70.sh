#!/usr/bin/env bash
# Повтор сборки в новом каталоге проекта. Рабочие библиотеки и веса остаются на месте.
set -euo pipefail
umask 077
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
out="$src/build"
test "$(realpath -m "$out")" = "$out"
test -f "$src/crates/Cargo.lock" && test -f "$src/csrc/sm70/CMakeLists.txt"
test -s "$src/tools/llrunner/rust.sha256"
if [[ "${1-}" == --проверка ]];then set -- общий "$@";fi
if (( $# > 2 )) || { (( $# == 2 )) && [[ "$2" != --проверка ]]; }; then
    echo "Использование: $0 [общий|int8|гибрид] [--проверка]" >&2
    exit 2
fi
profile="${1:-общий}"
case "$profile" in
    общий) fast=OFF; opt=OFF ;;
    int8) fast=ON; opt=OFF ;;
    гибрид) fast=ON; opt=ON ;;
    *) echo "Доступны общий, int8 и гибрид" >&2; exit 2 ;;
esac
export PATH="/usr/bin:/bin:$PATH" NVCC=/usr/bin/nvcc CUDACXX=/usr/bin/nvcc CUDA_HOME=/usr
export CXX=/usr/bin/g++-14 CC=/usr/bin/gcc-14 CUDAHOSTCXX=/usr/bin/g++-14
/usr/bin/nvcc --version |grep -F 'release 12.9,'
printf 'Исходники %s\nПрофиль %s, SM70, NT=%s, UNROLL=%s\n' "$src" "$profile" "$fast" "$opt"
if [[ "${2-}" == --проверка ]]; then
    command -v cmake ninja "$CXX" "$CC" >/dev/null
    exit 0
fi
mkdir -p "$out"
stage=$(mktemp -d "$out/сборка-XXXXXXXX")
test "$(realpath "$stage")" = "$stage"
export TMPDIR="$stage" XDG_CACHE_HOME="$stage/кэш" CARGO_HOME="$stage/cargo" CARGO_TARGET_DIR="$stage/target"
export CUDA_CACHE_PATH="$stage/кэш/cuda" CARGO_BUILD_JOBS=10
echo "Сборка в $stage"
cd "$stage"
if ! command -v cargo >/dev/null || ! rustc --version |grep -q 'rustc 1.95.0 ';then
    while read -r hash file;do
        curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' "https://static.rust-lang.org/dist/2026-04-16/$file.tar.xz" -o "$file.tar.xz"
        echo "$hash  $file.tar.xz" |sha256sum --check
        tar -xf "$file.tar.xz"
        "$file/install.sh" --prefix="$stage/rust" --disable-ldconfig
    done < "$src/tools/llrunner/rust.sha256"
    export PATH="$stage/rust/bin:$PATH"
fi
cmake -S "$src/csrc/sm70" -B "$stage/cpp" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
    -DCMAKE_CXX_COMPILER="$CXX" -DCUDAToolkit_ROOT=/usr -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DLLR_QUOKKA_DIRECT="$fast" -DLLR_QUOKKA_SP_ORDER="$fast" -DLLR_QUOKKA_UNROLL="$opt" \
    -DLLR_QUOKKA_GROUP=OFF -DLLR_QUOKKA_TILE=OFF \
    -DLLR_QUOKKA_NN=OFF -DLLR_QUOKKA_NT="$fast" -DLLR_QUOKKA_VEC=OFF -DLLR_QUOKKA_PERM=OFF
cmake --build "$stage/cpp" --target 1cat_sm70 --parallel 10
mkdir "$stage"/{lib,bin}
cp "$stage/cpp/lib1cat_sm70.so" "$stage/lib/"
export ONECAT_SM70_LIB_DIR="$stage/lib" LD_LIBRARY_PATH="$stage/lib:/usr/lib64"
cd "$src/crates"
cargo build --locked --release -p onecat-cli
cargo test --locked --release -p onecat-models --lib quokka
cd "$stage"
cp "$stage/target/release/onecat" bin/onecat
if [[ "$profile" != общий ]]; then ln bin/onecat bin/quokka; fi
sha256sum bin/onecat lib/lib1cat_sm70.so > SHA256SUMS
echo "Новая сборка в $stage"

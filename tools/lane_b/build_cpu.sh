#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "usage: $0 FEATURE_BUILD_DIR OUTPUT_DIR" >&2
    exit 2
fi
root=$(CDPATH= cd "$(dirname "$0")/../.." && pwd)
feature_build=$(CDPATH= cd "$1" && pwd)
mkdir -p "$2"
out=$(CDPATH= cd "$2" && pwd)
python_bin=${PYTHON:-python3}
torch_inc=$("$python_bin" -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent / "include")')
fmt_inc="$feature_build/_deps/fmt-src/include"
cxx=${CXX:-c++}
flags=(-std=c++17 -O3 -fPIC -I "$root" -I "$feature_build" -I "$fmt_inc" -I "$torch_inc" -I "$torch_inc/torch/csrc/api/include")

if [[ $(uname -s) == Darwin ]]; then
    suffix=dylib
    dynamic=-dynamiclib
else
    suffix=so
    dynamic=-shared
fi
"$cxx" "${flags[@]}" -c "$root/tools/lane_b/checks.cpp" -o "$out/checks.o"
"$cxx" "$dynamic" "$out/checks.o" -o "$out/liblane_b.$suffix"
"$cxx" "$out/checks.o" -o "$out/lane_b_memory"

if [[ ${LANE_B_FACE_ONLY:-0} == 1 ]]; then exit 0; fi
echo "Building the six-panel smoke driver"
pkg=$("$python_bin" -c 'import kintera; from pathlib import Path; print(Path(kintera.__file__).parent.parent)')
torch_root=$(dirname "$torch_inc")
flags+=(-I "$pkg/kintera" -I "$pkg/pyharp" -I "$feature_build/_deps/yaml-cpp-src/include" -I "$feature_build/_deps/eigen-src")
flags+=("-D_GLIBCXX_USE_CXX11_ABI=$("$python_bin" -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')")
for src in tools/lane_b/sphere.cpp tools/lane_b/smoke.cpp src/layout/seam_register.cpp; do
    "$cxx" "${flags[@]}" -c "$root/$src" -o "$out/$(basename "$src" .cpp).o"
done
libraries=(-L "$feature_build/lib" -lsnap_release -L "$torch_root/lib" -ltorch -ltorch_cpu -lc10)
for dir in "$feature_build/lib" "$torch_root/lib" "$pkg"/{kintera,pyharp,pydisort}/{lib,.dylibs}; do
    if [[ -d "$dir" ]]; then libraries+=("-Wl,-rpath,$dir"); fi
done
"$cxx" "$out/sphere.o" "$out/smoke.o" "$out/seam_register.o" "${libraries[@]}" -o "$out/lane_b_sphere"
for src in tools/lane_b/ark.cpp tools/lane_b/ark_test.cpp; do
    "$cxx" "${flags[@]}" -c "$root/$src" -o "$out/$(basename "$src" .cpp).o"
done
"$cxx" "$out/ark.o" "$out/ark_test.o" "${libraries[@]}" -o "$out/lane_b_ark_test"
for src in tools/lane_b/mesh_ark.cpp tools/lane_b/jupiter.cpp tools/lane_b/column.cpp src/hydro/hydro.cpp; do
    "$cxx" "${flags[@]}" -c "$root/$src" -o "$out/$(basename "$src" .cpp).o"
done
libraries+=("$feature_build/lib/libyaml-cpp.a" -L "$pkg/kintera/lib" -lkintera_release)
"$cxx" "$out/ark.o" "$out/mesh_ark.o" "$out/jupiter.o" "$out/column.o" "$out/sphere.o" "$out/seam_register.o" "$out/hydro.o" "${libraries[@]}" -o "$out/lane_b_jupiter"

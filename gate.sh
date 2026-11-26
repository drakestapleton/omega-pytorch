#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# gate.sh: Fail-closed end-to-end verification gate for omega-pytorch.
# Auto-detects host architecture (x86_64 vs aarch64), pins omc & vendored pure-Omega
# sources against OMEGA_CORE.lock, verifies 2x deterministic compilation for BOTH
# AArch64 and x86linux targets, builds libomega_pytorch.so with OMEGA_ABI_2.0 symbol
# visibility, runs native C + Python ctypes tests, and executes Helix egraph_opt -> dual_checker.
set -eu

export DO_NOT_TRACK=1
export DISABLE_TELEMETRY=1
export DISABLE_ERROR_REPORTING=1

ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
LOCK_FILE="$ROOT/OMEGA_CORE.lock"
BUILD="${OMEGA_PYTORCH_BUILD_DIR:-$ROOT/build}"

[ -r "$LOCK_FILE" ] || { echo "FAIL: missing $LOCK_FILE" >&2; exit 2; }

lock_val() {
    awk -F= -v k="$1" '$1 == k { print $2; exit }' "$LOCK_FILE"
}

PIN_OMC=$(lock_val OMC_SHA256)
PIN_NATIVE=$(lock_val NATIVE_OM_SHA256)
PIN_EGRAPH=$(lock_val EGRAPH_OPT_OM_SHA256)
PIN_DUAL=$(lock_val DUAL_CHECKER_OM_SHA256)
PIN_HLO=$(lock_val IRSTABLEHLO_OM_SHA256)

# Locate pinned seeded compiler omc
OMC="${OMEGA_OMC:-}"
if [ -z "$OMC" ]; then
    for cand in \
        "$ROOT/../omega-mv/seed/out/omc" \
        "/home/antigravity/drakestapleton/omega-mv/seed/out/omc" \
        "$HOME/canon/omega-mv/seed/out/omc"; do
        if [ -x "$cand" ]; then
            OMC="$cand"
            break
        fi
    done
fi
[ -n "$OMC" ] && [ -x "$OMC" ] || { echo "FAIL: executable seeded omc not found (set OMEGA_OMC)" >&2; exit 2; }

check_sha() {
    label="$1"
    file="$2"
    want="$3"
    got=$(sha256sum "$file" | awk '{print $1}')
    if [ "$got" != "$want" ]; then
        echo "FAIL: $label SHA-256 mismatch: got=$got expected=$want" >&2
        exit 69
    fi
}

echo "=== [1/7] Verify OMEGA_CORE.lock pinned digests ==="
check_sha "omc" "$OMC" "$PIN_OMC"
check_sha "bridge/native.om" "$ROOT/bridge/native.om" "$PIN_NATIVE"
check_sha "om/helix/egraph_opt.om" "$ROOT/om/helix/egraph_opt.om" "$PIN_EGRAPH"
check_sha "om/helix/dual_checker.om" "$ROOT/om/helix/dual_checker.om" "$PIN_DUAL"
check_sha "om/stablehlo/irstablehlo.om" "$ROOT/om/stablehlo/irstablehlo.om" "$PIN_HLO"
echo "LOCK PASS omc=$PIN_OMC"

HOST_ARCH=$(uname -m)
case "$HOST_ARCH" in
    x86_64)
        QEMU="${QEMU_AARCH64:-/usr/bin/qemu-aarch64-static}"
        [ -x "$QEMU" ] || { echo "FAIL: $QEMU required on x86_64 to run AArch64 seeded omc" >&2; exit 2; }
        run_omc() { "$QEMU" "$OMC"; }
        NATIVE_TARGET_ARG="x86linux"
        GCC_BTI_FLAGS=""
        echo "HOST_ARCH=x86_64 (omc via $QEMU; native host target=x86linux)"
        ;;
    aarch64)
        run_omc() { "$OMC"; }
        NATIVE_TARGET_ARG=""
        GCC_BTI_FLAGS="-mbranch-protection=standard"
        echo "HOST_ARCH=aarch64 (native omc; native host target=aarch64)"
        ;;
    *)
        echo "FAIL: unsupported host architecture: $HOST_ARCH" >&2
        exit 2
        ;;
esac

compile_a64() {
    run_omc < "$1" > "$2"
}

compile_x86() {
    { printf 'target x86linux\n'; cat "$1"; } | run_omc > "$2"
}

compile_host_exe() {
    src="$1"
    out="$2"
    if [ "$HOST_ARCH" = "x86_64" ]; then
        compile_x86 "$src" "$out.1"
        compile_x86 "$src" "$out.2"
    else
        compile_a64 "$src" "$out.1"
        compile_a64 "$src" "$out.2"
    fi
    cmp -s "$out.1" "$out.2" || { echo "FAIL: nondeterministic compile for $src" >&2; exit 1; }
    mv -f "$out.1" "$out"
    rm -f "$out.2"
    chmod 755 "$out"
}

compile_host_om2_exe() {
    src="$1"
    out="$2"
    if [ "$HOST_ARCH" = "x86_64" ]; then
        { printf 'target x86linux\nom2\n'; cat "$src"; } | run_omc > "$out.1"
        { printf 'target x86linux\nom2\n'; cat "$src"; } | run_omc > "$out.2"
    else
        { printf 'om2\n'; cat "$src"; } | run_omc > "$out.1"
        { printf 'om2\n'; cat "$src"; } | run_omc > "$out.2"
    fi
    cmp -s "$out.1" "$out.2" || { echo "FAIL: nondeterministic OM-2 compile for $src" >&2; exit 1; }
    mv -f "$out.1" "$out"
    rm -f "$out.2"
    chmod 755 "$out"
}

rm -rf "$BUILD"
mkdir -p "$BUILD/gen" "$BUILD/helix"

echo "=== [2/7] Deterministic 2x compilation of torch_omega_unit.om (AArch64 + x86linux) ==="
compile_a64 "$ROOT/om/torch_omega_unit.om" "$BUILD/torch_omega_unit.a64.bin.1"
compile_a64 "$ROOT/om/torch_omega_unit.om" "$BUILD/torch_omega_unit.a64.bin.2"
cmp -s "$BUILD/torch_omega_unit.a64.bin.1" "$BUILD/torch_omega_unit.a64.bin.2" || {
    echo "FAIL: torch_omega_unit.om AArch64 build nondeterministic" >&2; exit 1;
}
mv -f "$BUILD/torch_omega_unit.a64.bin.1" "$BUILD/torch_omega_unit.a64.bin"
rm -f "$BUILD/torch_omega_unit.a64.bin.2"

compile_x86 "$ROOT/om/torch_omega_unit.om" "$BUILD/torch_omega_unit.x86.bin.1"
compile_x86 "$ROOT/om/torch_omega_unit.om" "$BUILD/torch_omega_unit.x86.bin.2"
cmp -s "$BUILD/torch_omega_unit.x86.bin.1" "$BUILD/torch_omega_unit.x86.bin.2" || {
    echo "FAIL: torch_omega_unit.om x86linux build nondeterministic" >&2; exit 1;
}
mv -f "$BUILD/torch_omega_unit.x86.bin.1" "$BUILD/torch_omega_unit.x86.bin"
rm -f "$BUILD/torch_omega_unit.x86.bin.2"

A64_SHA=$(sha256sum "$BUILD/torch_omega_unit.a64.bin" | awk '{print $1}')
X86_SHA=$(sha256sum "$BUILD/torch_omega_unit.x86.bin" | awk '{print $1}')
echo "DETERMINISM PASS a64=${A64_SHA} ($(wc -c < "$BUILD/torch_omega_unit.a64.bin")B) x86=${X86_SHA} ($(wc -c < "$BUILD/torch_omega_unit.x86.bin")B)"

echo "=== [3/7] Build native.om, egraph_opt.om, dual_checker.om, irstablehlo.om (2x deterministic) ==="
compile_host_exe "$ROOT/bridge/native.om" "$BUILD/native"
compile_host_om2_exe "$ROOT/om/helix/egraph_opt.om" "$BUILD/helix/egraph_opt"
compile_host_om2_exe "$ROOT/om/helix/dual_checker.om" "$BUILD/helix/dual_checker"
compile_host_exe "$ROOT/om/stablehlo/irstablehlo.om" "$BUILD/irstablehlo"

echo "=== [4/7] Generate ABI v2 C/H bindings & build libomega_pytorch.so (OMEGA_ABI_2.0) ==="
if [ "$HOST_ARCH" = "x86_64" ]; then
    HOST_UNIT_BIN="$BUILD/torch_omega_unit.x86.bin"
else
    HOST_UNIT_BIN="$BUILD/torch_omega_unit.a64.bin"
fi

BIN_LEN=$(wc -c < "$HOST_UNIT_BIN" | tr -d ' ')
BIN_LEN_8=$(printf '%08d' "$BIN_LEN")
{
    cat "$ROOT/om/torch_omega_unit.om"
    printf '\000%s' "$BIN_LEN_8"
    cat "$HOST_UNIT_BIN"
    printf 'omega-unit torch_omega_unit %s\n' "$PIN_OMC"
} > "$BUILD/torch_omega_unit.frame"

if [ -n "$NATIVE_TARGET_ARG" ]; then
    "$BUILD/native" c "$NATIVE_TARGET_ARG" < "$BUILD/torch_omega_unit.frame" > "$BUILD/gen/omega_pytorch.c"
    "$BUILD/native" h "$NATIVE_TARGET_ARG" < "$BUILD/torch_omega_unit.frame" > "$BUILD/gen/omega_pytorch.h"
    "$BUILD/native" ident "$NATIVE_TARGET_ARG" < "$BUILD/torch_omega_unit.frame" > "$BUILD/gen/omega_pytorch.ident"
else
    "$BUILD/native" c < "$BUILD/torch_omega_unit.frame" > "$BUILD/gen/omega_pytorch.c"
    "$BUILD/native" h < "$BUILD/torch_omega_unit.frame" > "$BUILD/gen/omega_pytorch.h"
    "$BUILD/native" ident < "$BUILD/torch_omega_unit.frame" > "$BUILD/gen/omega_pytorch.ident"
fi
IDENT_LINE=$(cat "$BUILD/gen/omega_pytorch.ident")
echo "ABI_V2_IDENT=$IDENT_LINE"

cat > "$BUILD/omega2.ver" <<'EOF'
OMEGA_ABI_2.0 {
    global:
        omega2_*;
    local:
        *;
};
EOF

# shellcheck disable=SC2086
gcc -std=c11 -O2 -Wall -Wextra -Werror $GCC_BTI_FLAGS -shared -fPIC \
    -Wl,-soname,libomega_pytorch.so.2 -Wl,--version-script="$BUILD/omega2.ver" \
    "$BUILD/gen/omega_pytorch.c" -o "$BUILD/libomega_pytorch.so.2" -lpthread
ln -sf libomega_pytorch.so.2 "$BUILD/libomega_pytorch.so"

readelf -W --version-info "$BUILD/libomega_pytorch.so" | grep -q 'OMEGA_ABI_2.0'
echo "SHLIB PASS build/libomega_pytorch.so (OMEGA_ABI_2.0 symbol version verified)"

echo "=== [5/7] Build & run native C ABI v2 test (adapter/test_pytorch_bridge.c) ==="
gcc -std=c11 -O2 -Wall -Wextra -Werror -I"$BUILD/gen" \
    "$ROOT/adapter/test_pytorch_bridge.c" \
    "$BUILD/libomega_pytorch.so" \
    -Wl,-rpath,"$BUILD" -ldl -lpthread \
    -o "$BUILD/test_pytorch_bridge"
"$BUILD/test_pytorch_bridge" "$BUILD/libomega_pytorch.so"

echo "=== [6/7] Run Python ctypes & FX backend suite (tests/test_omega_pytorch.py) ==="
PYTHONPATH="$ROOT/python" OMEGA_PYTORCH_LIB="$BUILD/libomega_pytorch.so" \
    python3 "$ROOT/tests/test_omega_pytorch.py"

echo "=== [7/7] Run Helix verified equality-saturation pipeline (egraph_opt -> dual_checker) ==="
"$BUILD/helix/egraph_opt" "$BUILD/helix/helix_kernels.egp2"
"$BUILD/helix/dual_checker" "$BUILD/helix/helix_kernels.egp2"

echo "OMEGA-PYTORCH GATE PASS"

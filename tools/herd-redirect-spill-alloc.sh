#!/usr/bin/env bash
# Redirect the array allocations of one translation unit (upstream spill.cpp) to the
# stable-checkpoint adapter, leaving every other TU on the ordinary allocator.
#
# The caller passes the toolchain's objcopy as "--objcopy=<path>" ahead of the real
# command, because the launcher is otherwise argument-blind:
#
#   CXX_COMPILER_LAUNCHER = <this script>;--objcopy=<CMAKE_OBJCOPY>;<previous launchers...>
#
# Fail-closed: if spill.cpp no longer references the nothrow array new[] and a
# delete[] to pair it with, the adapter would never run and the checkpoint stall
# would silently return.  That is a build error, not a no-op.
set -u

objcopy=""
while (( $# > 0 )); do
    case "$1" in
        --objcopy=*) objcopy="${1#--objcopy=}"; shift ;;
        "") shift ;;   # an empty chained entry must not become the command
        *) break ;;
    esac
done
if [[ -z "$objcopy" ]]; then
    echo "stable-checkpoint: the compile launcher needs --objcopy=<path>" >&2
    exit 1
fi
nm="${objcopy%objcopy}nm"
if [[ ! -x "$objcopy" || ! -x "$nm" ]]; then
    echo "stable-checkpoint: objcopy/nm not executable: $objcopy / $nm" >&2
    exit 1
fi

args=("$@")
out=""
for ((i = 0; i < ${#args[@]}; i++)); do
    if [[ "${args[i]}" == "-o" ]] && (( i + 1 < ${#args[@]} )); then
        out="${args[i + 1]}"
        break
    fi
    if [[ "${args[i]}" == -o?* ]]; then
        out="${args[i]#-o}"
    fi
done

"$@"
rc=$?
if [[ $rc -ne 0 || -z "$out" || ! -f "$out" ]]; then
    exit $rc
fi
case "$out" in
    *spill.cpp.o) ;;
    *) exit 0 ;;
esac

# Already redirected: the object was rebuilt with the same launcher.
if "$nm" -u "$out" 2>/dev/null | grep -q 'herd_sc_new_array_nothrow'; then
    exit 0
fi

undef="$("$nm" -u "$out" 2>/dev/null || true)"
if ! grep -q '_ZnamRKSt9nothrow_t' <<<"$undef"; then
    echo "stable-checkpoint: spill.cpp.o references no nothrow operator new[];" \
         "the array-allocation redirect cannot be applied (upstream changed?)" >&2
    exit 1
fi
if ! grep -qE '_ZdaPv(m)?' <<<"$undef"; then
    echo "stable-checkpoint: spill.cpp.o references no operator delete[];" \
         "a pooled pointer would fall into a plain delete[]" >&2
    exit 1
fi

exec "$objcopy" \
    --redefine-sym _ZnamRKSt9nothrow_t=herd_sc_new_array_nothrow \
    --redefine-sym _ZdaPv=herd_sc_delete_array \
    --redefine-sym _ZdaPvm=herd_sc_delete_array_sized \
    "$out"

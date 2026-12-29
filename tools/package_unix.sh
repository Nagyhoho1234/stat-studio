#!/usr/bin/env bash
# Builds the macOS or Linux package and tests the finished archive with an empty environment.
# Usage: tools/package_unix.sh <build folder> <output folder>
# On Linux, ST_MAX_GLIBC=2.28 refuses a package that needs a newer glibc.
set -euo pipefail
build=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
work=$(mktemp -d)
mount=""
trap '[ -z "$mount" ] || hdiutil detach -quiet "$mount" || true; rm -rf "$work"' EXIT

(cd "$build" && cpack -B "$work/cpack" >"$work/cpack.log" 2>&1) || { tail -40 "$work/cpack.log"; exit 1; }

clean() { env -i HOME="$work" PATH=/usr/bin:/bin QT_QPA_PLATFORM="${platform:-offscreen}" "$@"; }

if [ "$(uname)" = Darwin ]; then
    package=$(ls "$work"/cpack/*.dmg)
    mkdir "$work/image"
    hdiutil attach -quiet -nobrowse -readonly -mountpoint "$work/image" "$package"
    mount="$work/image"
    cp -R "$mount/StatStudio.app" "$work/"
    app="$work/StatStudio.app/Contents"
    bin="$app/MacOS"
    codesign --verify --deep --strict "$work/StatStudio.app"
    # Everything must come from the bundle or from the system.
    foreign=$(find "$app" -type f \( -perm -100 -o -name '*.dylib' \) -exec otool -L {} + 2>/dev/null |
        awk '/^[[:space:]]/{print $1}' | grep -v '^/System/\|^/usr/lib/\|^@' | sort -u || true)
else
    package=$(ls "$work"/cpack/*.tar.gz)
    tar -xzf "$package" -C "$work"
    root=$(ls -d "$work"/StatStudio-*)
    bin="$root/bin"
    foreign=$(find "$root" -type f \( -name '*.so*' -o -path '*/bin/S*' -o -name statcli \) -exec env -i LD_LIBRARY_PATH="$root/lib" ldd {} + 2>/dev/null |
        awk '/not found/{print} /=> \//{print $3}' | grep -v "^$work" | grep "not found\|libQt6\|libicu\|libtinyxml2\|libstdc\|libgcc_s\|^/[^lu]" | sort -u || true)
fi
if [ "$(uname)" = Linux ]; then
    glibc=$(find "$root" -type f \( -name '*.so*' -o -path '*/bin/S*' -o -name statcli \) -exec objdump -T {} + 2>/dev/null |
        grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1 | cut -d_ -f2)
    echo "Needs glibc $glibc"
    if [ -n "${ST_MAX_GLIBC:-}" ] && [ "$(printf '%s\n' "$glibc" "$ST_MAX_GLIBC" | sort -V | tail -1)" != "$ST_MAX_GLIBC" ]; then
        echo "More than the allowed $ST_MAX_GLIBC"
        exit 1
    fi
fi
if [ -n "$foreign" ]; then
    echo "Depends on files outside the package:"
    echo "$foreign"
    exit 1
fi
clean "$bin/statcli" self-test | tail -1
clean "$bin/StatStudio" --self-test | tail -1
cp "$package" "$out/"
echo "Package test: PASS  $out/$(basename "$package")  ($(du -h "$package" | cut -f1 | tr -d ' '))"

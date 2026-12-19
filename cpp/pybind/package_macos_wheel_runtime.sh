#!/usr/bin/env bash
# RealSense can link libusb into libOpen3D or the Python extensions.
# Rewrite only staged binaries and keep the shared library replaceable.
set -euo pipefail
dest=$1
runtime=$2
archive=$3
folder=libusb-1.0
name=$folder.0.dylib
library="$dest/$folder/$name"
relative="@loader_path/$folder/$name"

libusb_paths() {
    otool -arch all -L "$1" | sed -nE 's|^[[:space:]]+((.*/)?libusb-1\.0(\.0)?\.dylib) \(.*|\1|p' | sort -u
}

for binary in "$dest"/*.dylib "$dest"/*.so; do
    [ -f "$binary" ] || continue
    paths=$(libusb_paths "$binary")
    [ -n "$paths" ] || continue

    if [ ! -f "$library" ]; then
        mkdir -p "$dest/$folder"
        cp "$runtime/lib/$name" "$runtime/COPYING" "$runtime/AUTHORS" "$runtime/$archive" "$dest/$folder/"
        install_name_tool -id "@rpath/$name" "$library"
        codesign --force --sign - "$library"
        echo "This wheel uses libusb (LGPL-2.1-or-later). See open3d/$folder for its license and source." >> "$dest/../LICENSE.txt"
    fi
    read -r -a archs <<< "$(lipo -archs "$binary")"
    if ! lipo "$library" -verify_arch "${archs[@]}"; then
        echo "Bundled libusb lacks an architecture required by $binary" >&2
        exit 1
    fi
    # A universal binary can use different Homebrew prefixes in each slice.
    changes=()
    while IFS= read -r usb; do
        changes+=(-change "$usb" "$relative")
    done <<< "$paths"
    install_name_tool "${changes[@]}" "$binary"
    codesign --force --sign - "$binary"
    if [ "$(libusb_paths "$binary")" != "$relative" ]; then
        echo "Could not relocate libusb for $binary" >&2
        exit 1
    fi
done

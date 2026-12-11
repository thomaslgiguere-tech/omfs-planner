#!/bin/sh
# Compiles Segmentator.app on this Mac (Xcode command line tools only: no Xcode, no Apple signature needed;
# built locally, macOS does not quarantine it). Usage: tools/build_segmentator.sh [destination folder]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC="$ROOT/segmentator"
DEST=${1:-"$SRC/build"}
APP="$DEST/Segmentator.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
swiftc -O -swift-version 5 -parse-as-library -target arm64-apple-macos14 \
    "$SRC"/Sources/*.swift -o "$APP/Contents/MacOS/Segmentator"
cp "$SRC/Info.plist" "$APP/Contents/Info.plist"
cp "$SRC/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"    # redrawn by tools/make_segmentator_icon.swift
codesign --force --sign - "$APP"       # ad-hoc: enough for an app built on the Mac that runs it
echo "$APP"

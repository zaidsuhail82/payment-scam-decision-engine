#!/bin/sh
# Build step for the hosted demo on Vercel (see vercel.json).
set -eu

# LightGBM links against the system OpenMP runtime (libgomp), which Vercel's function runtime does
# not include. The build image runs the same Amazon Linux 2023 base, so copy the library from there
# into the bundle. app.py loads it before importing LightGBM.
dnf install -y libgomp >/dev/null 2>&1 || true
lib=""
for candidate in /usr/lib64/libgomp.so.1 /lib64/libgomp.so.1 /usr/lib/x86_64-linux-gnu/libgomp.so.1; do
  if [ -e "$candidate" ]; then lib="$candidate"; break; fi
done
if [ -z "$lib" ]; then
  echo "libgomp.so.1 was not found in the build image" >&2
  exit 1
fi
mkdir -p vendor
cp -L "$lib" vendor/libgomp.so.1
echo "Bundled $lib"

cd web
npm ci --no-audit --no-fund
npm run build

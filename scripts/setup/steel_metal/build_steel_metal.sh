#!/usr/bin/env bash
set -euo pipefail
# Match the bindings locked in pixi.toml. Conda's Python can request an older
# default shader language. Steel uses nextafter, introduced in MSL 3.1.
root="$(cd "$(dirname "$0")/../../.." && pwd)"
revision=f005504f95709c20bb6ca2c2c00ac44291e648cd
src="$root/.pixi/steel-metal/$revision"
if [[ ! -d "$src/.git" ]]; then
    git clone --no-checkout https://github.com/skild-ai/steel-metal.git "$src"
fi
git -C "$src" checkout --quiet --detach "$revision"
for patch in "$root"/scripts/setup/steel_metal/steel-metal-*.patch; do
    if ! git -C "$src" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$src" apply "$patch"
    fi
done
swift build --package-path "$src" -c release --product SteelC

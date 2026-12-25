#!/usr/bin/env bash
if [[ -z "${DISPLAY:-}" ]]; then
    printf '%s\n' 'No X11 display is set. Open a terminal inside Oscar Open OnDemand Desktop and run this script there.' >&2
    exit 1
fi

if command -v xdpyinfo >/dev/null && ! xdpyinfo >/dev/null 2>&1; then
    printf 'Cannot connect to X11 display %s. Run this script from a terminal inside Oscar Open OnDemand Desktop.\n' "$DISPLAY" >&2
    exit 1
fi

module load nvhpc/25.5-ar5i && XDG_CACHE_HOME="$(mktemp -d /tmp/nsys-cache.XXXXXX)" XDG_CONFIG_HOME="$(mktemp -d /tmp/nsys-config.XXXXXX)" "$(dirname "$(command -v nsys)")/nsys-ui" /oscar/home/szeng26/agi-brown-train/artifacts/profiles/qwen-parallel-nsys/step-9624918.nsys-rep

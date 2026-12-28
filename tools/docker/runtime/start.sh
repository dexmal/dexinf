#!/bin/sh
set -eu

usage() {
    printf '%s\n' 'Usage: serve --bundle PATH [OPTIONS]' \
        '       infer --bundle PATH --request PATH --out PATH [OPTIONS]' \
        '       serve-checkpoint --model PATH --candidate [OPTIONS]'
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    serve-checkpoint) shift; exec /usr/local/bin/serve-checkpoint "$@" ;;
    serve|infer) ;;
    *) usage >&2; exit 2 ;;
esac

# Read --bundle without changing the arguments passed to the native CLI.
bundle=
need_bundle_path=
show_help=
for argument do
    if [ -n "$need_bundle_path" ]; then
        case "$argument" in
            ''|-*) printf '%s\n' '--bundle requires a path.' >&2; exit 2 ;;
        esac
        bundle=$argument
        need_bundle_path=
        continue
    fi
    case "$argument" in
        --bundle|--bundle=*)
            if [ -n "$bundle" ]; then
                printf '%s\n' 'Pass --bundle only once.' >&2
                exit 2
            fi
            case "$argument" in
                --bundle) need_bundle_path=1 ;;
                --bundle=) printf '%s\n' '--bundle requires a path.' >&2; exit 2 ;;
                *) bundle=${argument#--bundle=} ;;
            esac
            ;;
        -h|--help) show_help=1 ;;
        --) break ;;
    esac
done

if [ -z "$bundle" ]; then
    if [ -n "$show_help" ] && [ -z "$need_bundle_path" ]; then
        usage
        exit 0
    fi
    printf '%s\n' 'Mount an execution bundle and pass its path with --bundle.' >&2
    exit 2
fi

case "$bundle" in
    /*) ;;
    *) bundle="./$bundle" ;;
esac
binary="$bundle/runtime/bin/dexinf"
if [ -L "$bundle/runtime" ] || [ -L "$bundle/runtime/bin" ]; then
    printf '%s\n' 'Bundle executable directories must be regular directories.' >&2
    exit 2
fi
if [ ! -e "$binary" ] && [ ! -L "$binary" ] && [ -f "$bundle/manifest.json" ]; then
    entrypoint=$(realpath "$0")
    exec python3 "${DEXINF_RUNTIME_MATERIALIZER:-/opt/dexinf/bin/materialize.pyc}" \
        "$bundle" "$entrypoint" "$@"
fi
if [ -L "$binary" ] || [ ! -f "$binary" ] || [ ! -x "$binary" ]; then
    printf 'Bundle executable is missing or not executable at %s\n' "$binary" >&2
    exit 2
fi

bundle_lib="$bundle/runtime/lib"
LD_LIBRARY_PATH="$bundle_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -f "$bundle_lib/libdexinf_dm1.so" ]; then
    dm1_library_path=${DEXINF_DM1_LIBRARY_PATH:-}
    if [ -z "${DEXINF_DM1_LIBRARY_PATH+x}" ] && [ -r /opt/dexinf/dm1-library-path ]; then
        IFS= read -r dm1_library_path </opt/dexinf/dm1-library-path || :
    fi
    if [ -n "$dm1_library_path" ]; then
        LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$dm1_library_path"
    fi
fi
export LD_LIBRARY_PATH

exec "$binary" "$@"

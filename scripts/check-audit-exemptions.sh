#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "usage: $0 collect TARGET | check TREE_DIRECTORY" >&2
    exit 2
fi
case "$1" in
    collect)
        # --target alone cannot move Cargo's build dependencies or proc macros
        # to a different host. Never label a cross-resolved tree as native.
        host=$(rustc -vV | sed -n 's/^host: //p')
        if [[ "$host" != "$2" ]]; then
            echo "expected native Rust host $2, got '$host'" >&2
            exit 1
        fi
        tree=$(cargo tree --locked --workspace --target "$host" -e normal,build --prefix none --color never)
        printf 'host: %s\n%s\n' "$host" "$tree"
        exit 0 ;;
    check) tree_dir=$2 ;;
    *) echo "unknown audit check: $1" >&2; exit 2 ;;
esac

for target in x86_64-unknown-linux-gnu aarch64-apple-darwin x86_64-apple-darwin; do
    # Require a tree from every native host, including the CLI workspace root.
    tree=$(cat "$tree_dir/$target.tree")
    if [[ "${tree%%$'\n'*}" != "host: $target" ]] || ! grep -q '^graphrag-cli v[0-9]' <<<"$tree"; then
        echo "missing or mismatched native tree for $target" >&2
        exit 1
    fi

    # Match package names (not -derive siblings) including deduplicated entries
    # ending in ' (*)'.
    for crate in rsa crypto-bigint curve25519-dalek; do
        pattern="^$crate v"
        if grep -Eq "$pattern" <<<"$tree"; then
            echo "audit exemption is no longer safe: $crate is active for $target" >&2
            exit 1
        fi
    done
    echo "checked native dependency tree for $target"
done

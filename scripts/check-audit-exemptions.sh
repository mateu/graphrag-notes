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

reblessive_present=false
for target in x86_64-unknown-linux-gnu aarch64-apple-darwin x86_64-apple-darwin; do
    # Require a tree from every native host, including the CLI workspace root.
    tree=$(cat "$tree_dir/$target.tree")
    if [[ "${tree%%$'\n'*}" != "host: $target" ]] || ! grep -q '^graphrag-cli v[0-9]' <<<"$tree"; then
        echo "missing or mismatched native tree for $target" >&2
        exit 1
    fi

    # rkyv 0.8 is not affected by RUSTSEC-2026-0235. Match package names (not
    # -derive siblings) including deduplicated entries ending in ' (*)'.
    for crate in rkyv rsa crypto-bigint curve25519-dalek; do
        pattern="^$crate v"
        if [[ "$crate" == rkyv ]]; then pattern+='0[.]7[.]'; fi
        if grep -Eq "$pattern" <<<"$tree"; then
            echo "audit exemption is no longer safe: $crate is active for $target" >&2
            exit 1
        fi
    done
    if grep -q '^reblessive v0[.]4[.]' <<<"$tree"; then
        reblessive_present=true
    fi
    echo "checked native dependency tree for $target"
done

# RUSTSEC-2026-0454 is one shared exemption. Retire it only when no release
# graph needs it, not when the first target drops this dependency (#246).
if [[ "$reblessive_present" != true ]]; then
    echo 'RUSTSEC-2026-0454 exemption is stale: reblessive 0.4 is gone from every native release; remove it (#246)' >&2
    exit 1
fi

#!/usr/bin/env bash
set -euo pipefail

# Without arguments (as in CI), check every native release target. Cargo can
# resolve each graph on the same host without building or cross-compiling it.
if (( $# == 0 )); then
    set -- x86_64-unknown-linux-gnu aarch64-apple-darwin x86_64-apple-darwin
fi

for target in "$@"; do
    dependency_tree="$(cargo tree --locked --workspace --target "$target" -e normal,build --prefix none --color never)"

    # RUSTSEC-2026-0235 applies to rkyv 0.7 only; SurrealDB 3.3 uses the
    # non-affected 0.8 series for its native full-text dictionary dependency.
    for crate in "rkyv v0.7" rsa crypto-bigint; do
        if grep -Eq "^${crate}" <<<"$dependency_tree"; then
            echo "audit exemption is no longer safe: ${crate} is active for ${target}" >&2
            exit 1
        fi
    done

    # The Dalek exemption relies on the package being absent, not on a CPU
    # feature or a version guess. Match the package, not its -derive sibling.
    if grep -q '^curve25519-dalek v' <<<"$dependency_tree"; then
        echo "RUSTSEC-2026-0620: curve25519-dalek is active for ${target}; reassess the exemption" >&2
        exit 1
    fi

    # RUSTSEC-2026-0454 is reachable but temporary (#246): once the SurrealDB 4.x
    # upgrade drops reblessive, the exemption must be removed rather than linger.
    if ! grep -Eq "^reblessive v0\.4" <<<"$dependency_tree"; then
        echo "RUSTSEC-2026-0454 exemption is stale: reblessive 0.4 is gone; remove it (#246)" >&2
        exit 1
    fi

    echo "audit exemption checks passed for ${target}"
done

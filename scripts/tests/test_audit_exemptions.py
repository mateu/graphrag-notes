"""Exercise fail-closed behavior without querying a registry or compiling Rust."""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "check-audit-exemptions.sh"
RELEASE_TARGETS = runpy.run_path(str(SCRIPT.with_name("package-release.py")))["TARGETS"]
LINUX = "x86_64-unknown-linux-gnu"


# SurrealDB 3.x reaches reblessive 0.4; its RUSTSEC-2026-0454 exemption is
# temporary (#246) and the script requires it to stay present.
REBLESSIVE = "reblessive v0.4.3"


class AuditExemptionTests(unittest.TestCase):
    def check_tree(self, tree, status=0, *, affected_target=LINUX, args=()):
        # Only one target gets the supplied tree/status, so a Linux-only check
        # cannot pass the macOS negative controls just by checking Linux twice.
        with tempfile.TemporaryDirectory() as directory:
            cargo = Path(directory) / "cargo"
            cargo.write_text(
                '#!/bin/sh\nset -eu\n'
                'test "$*" = "tree --locked --workspace --target $5 '
                '-e normal,build --prefix none --color never" || exit 99\n'
                'if [ "$5" != "$AUDIT_TEST_TARGET" ]; then\n'
                '    printf "%s\\n" "$AUDIT_CLEAN_TREE"; exit 0\n'
                'fi\n'
                'printf "%s\\n" "$AUDIT_TEST_TREE"\n'
                'exit "$AUDIT_TEST_STATUS"\n'
            )
            cargo.chmod(0o755)
            return subprocess.run(
                ["bash", str(SCRIPT), *args], capture_output=True, text=True,
                env={**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"],
                     "AUDIT_TEST_TARGET": affected_target, "AUDIT_CLEAN_TREE": REBLESSIVE,
                     "AUDIT_TEST_TREE": tree, "AUDIT_TEST_STATUS": str(status)},
            )

    def test_unreachable_exemptions_pass(self):
        result = self.check_tree(f"aws-lc-rs v1.18.0\ncurve25519-dalek-derive v0.1.1\n{REBLESSIVE}")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertCountEqual(result.stdout.splitlines(),
                              [f"audit exemption checks passed for {t}" for t in RELEASE_TARGETS])

    def test_dalek_on_any_one_release_target_fails(self):
        for target in RELEASE_TARGETS:
            with self.subTest(target=target):
                result = self.check_tree(f"{REBLESSIVE}\ncurve25519-dalek v4.1.3 (*)", affected_target=target)
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(f"RUSTSEC-2026-0620: curve25519-dalek is active for {target}", result.stderr)

    def test_explicit_target_checks_only_that_target(self):
        result = self.check_tree(f"{REBLESSIVE}\ncurve25519-dalek v4.1.3", args=("aarch64-apple-darwin",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["audit exemption checks passed for aarch64-apple-darwin"])

    def test_each_reachable_exemption_fails_including_deduplicated_entries(self):
        for crate, version in (("rkyv", "0.7.46"), ("rsa", "0.5.5"), ("crypto-bigint", "0.5.5")):
            with self.subTest(crate=crate):
                result = self.check_tree(f"graphrag-cli v0.1.0\n{REBLESSIVE}\n{crate} v{version} (*)")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"{crate}" + (" v0.7" if crate == "rkyv" else "") + " is active", result.stderr)

        # SurrealDB 3.3 reaches the non-affected rkyv 0.8 series natively.
        self.assertEqual(self.check_tree(f"rkyv v0.8.18\n{REBLESSIVE}").returncode, 0)

    def test_stale_reblessive_exemption_fails(self):
        for tree in ("graphrag-cli v0.1.0\naws-lc-rs v1.18.0", "reblessive v0.5.0"):
            with self.subTest(tree=tree):
                result = self.check_tree(tree)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("RUSTSEC-2026-0454 exemption is stale", result.stderr)
                self.assertNotIn(f"passed for {LINUX}", result.stdout)

    def test_failed_dependency_resolution_cannot_pass_as_an_empty_tree(self):
        for target in RELEASE_TARGETS:
            with self.subTest(target=target):
                result = self.check_tree("", status=101, affected_target=target)
                self.assertEqual(result.returncode, 101, result.stderr)
                self.assertNotIn(f"passed for {target}", result.stdout)


if __name__ == "__main__":
    unittest.main()

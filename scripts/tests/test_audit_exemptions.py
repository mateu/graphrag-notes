"""Exercise native collection and cross-host exemption policy without the network."""

import os
from pathlib import Path
import re
import runpy
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "check-audit-exemptions.sh"
RELEASE_TARGETS = runpy.run_path(str(SCRIPT.with_name("package-release.py")))["TARGETS"]
LINUX = "x86_64-unknown-linux-gnu"
CLI = "graphrag-cli v0.1.0"
REBLESSIVE = "reblessive v0.4.3 (*)"


def tree(target, *packages):
    return "\n".join([f"host: {target}", CLI, *packages]) + "\n"


class AuditExemptionTests(unittest.TestCase):
    def check(self, trees):
        with tempfile.TemporaryDirectory() as directory:
            for target, text in trees.items():
                (Path(directory) / f"{target}.tree").write_text(text)
            return subprocess.run(["bash", str(SCRIPT), "check", directory], capture_output=True, text=True)

    def collect(self, target=LINUX, host=LINUX, cargo_status=0):
        with tempfile.TemporaryDirectory() as directory:
            for name, body in {
                "rustc": 'test "$*" = "-vV" || exit 99\nprintf "host: %s\\n" "$TEST_HOST"',
                "cargo": 'test "$*" = "tree --locked --workspace --target $TEST_HOST -e normal,build '
                         '--prefix none --color never" || exit 99\nprintf "%s\\n" "$TEST_TREE"\nexit "$TEST_STATUS"',
            }.items():
                exe = Path(directory) / name
                exe.write_text(f"#!/bin/sh\nset -eu\n{body}\n")
                exe.chmod(0o755)
            return subprocess.run(
                ["bash", str(SCRIPT), "collect", target], capture_output=True, text=True,
                env={**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"],
                     "TEST_HOST": host, "TEST_TREE": CLI, "TEST_STATUS": str(cargo_status)},
            )

    def test_collect_requires_native_host_and_successful_resolution(self):
        for target in RELEASE_TARGETS:
            with self.subTest(target=target):
                good = self.collect(target, target)
                self.assertEqual(good.returncode, 0, good.stderr)
                self.assertEqual(good.stdout, tree(target))
                bad = self.collect(target, "different-host")
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("expected native Rust host", bad.stderr)
                self.assertEqual(bad.stdout, "")
                failed = self.collect(target, target, 101)
                self.assertEqual(failed.returncode, 101)
                self.assertEqual(failed.stdout, "")

    def test_matrix_matches_release_host_and_target_pairs(self):
        workflows = SCRIPT.parents[1] / ".github/workflows"

        def pairs(filename, job):
            after_job = (workflows / filename).read_text().split(f"\n  {job}:\n", 1)[1]
            block = re.split(r"^  [\w-]+:$", after_job, maxsplit=1, flags=re.M)[0]
            return re.findall(r"^\s*- runner: ([\w.-]+)\n\s+target: ([\w.-]+)$", block, re.M)

        audit = pairs("rust-ci.yml", "native-audit-tree")
        self.assertCountEqual(audit, pairs("release.yml", "build"))
        self.assertCountEqual([target for _, target in audit], RELEASE_TARGETS)

    def test_reachable_exemptions_fail_on_each_target(self):
        for target in RELEASE_TARGETS:
            for crate, version in (("curve25519-dalek", "4.1.3"), ("rkyv", "0.7.46"),
                                   ("rsa", "0.5.5"), ("crypto-bigint", "0.5.5")):
                with self.subTest(target=target, crate=crate):
                    trees = {t: tree(t, REBLESSIVE) for t in RELEASE_TARGETS}
                    trees[target] = tree(target, REBLESSIVE, f"{crate} v{version} (*)")
                    result = self.check(trees)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(f"{crate} is active for {target}", result.stderr)

    def test_mixed_reblessive_presence_keeps_shared_exemption(self):
        for remaining in RELEASE_TARGETS:
            with self.subTest(remaining=remaining):
                trees = {t: tree(t, "reblessive v0.40.0", "rkyv v0.8.18", "curve25519-dalek-derive v0.1.1")
                         for t in RELEASE_TARGETS}
                trees[remaining] += REBLESSIVE + "\n"
                result = self.check(trees)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertCountEqual(result.stdout.splitlines(),
                                      [f"checked native dependency tree for {t}" for t in RELEASE_TARGETS])

    def test_stale_only_when_all_graphs_lack_reblessive_04(self):
        result = self.check({t: tree(t, "reblessive v0.5.0") for t in RELEASE_TARGETS})
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("RUSTSEC-2026-0454 exemption is stale", result.stderr)

    def test_missing_empty_or_mislabeled_tree_fails_even_if_another_contains_reblessive(self):
        for target in RELEASE_TARGETS:
            for replacement in (None, "", f"host: {target}\n", tree("wrong-host", REBLESSIVE)):
                with self.subTest(target=target, replacement=replacement):
                    trees = {t: tree(t, REBLESSIVE) for t in RELEASE_TARGETS if t != target}
                    if replacement is not None:
                        trees[target] = replacement
                    result = self.check(trees)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(target, result.stderr)
                    self.assertNotIn("exemption is stale", result.stderr)


if __name__ == "__main__":
    unittest.main()

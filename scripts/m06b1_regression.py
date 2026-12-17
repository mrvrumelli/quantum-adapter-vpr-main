"""Summarize selected pytest runs and verify M08-A/M09-A files without inference."""

from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

BUILD = Path("build/m06b1-final")
CLASSICAL = Path("results/sf_xl/small/classical")
CACHE = Path("cache/sf_xl/small")
REFERENCE = "90324174972bbaa102f250bb005fd9bdb8067e2e"
PRE_QUANTUM = {
    "main": "ca4fe0791cbb61fa1e3df7972c35a9390d558130",
    "global": "885bf6e7d7b9ee97d6042c56cadb1efbf4b79a8f",
    "large": "61101e9150f5efa845e5b08f7fc06ba7d0f672ed",
    "small": "c6a30ed83b1cd1184d014a25872f1a467d9a2b67",
}


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def artifacts(reference):
    # Recreate the path-sorted shasum inventory used in the original M06-B.1 report.
    files = sorted(p for p in CLASSICAL.rglob("*") if p.is_file())
    hashes = {p: digest(p) for p in files}
    lines = "".join(f"{h}  {p}\n" for p, h in hashes.items()).encode()
    after = hashlib.sha256(lines).hexdigest()
    before = digest(BUILD / "before.sha")
    require(before == after == reference["after_sha256"], "Classical inventory changed")
    m8, m9 = CLASSICAL / "m08a_final", CLASSICAL / "m09a"
    train = json.loads((m8 / "provenance.json").read_text())
    evaluation = json.loads((m9 / "provenance.json").read_text())
    plan = hashes[m8 / "evaluation_manifest.json"]
    require(plan == train["evaluation_manifest_sha256"] == evaluation["frozen_plan_sha256"],
            "M08-A plan changed")
    checkpoints = [entry for run in train["runs"] for entry in run["checkpoints"].values()]
    for checkpoint in checkpoints:
        require(hashes[Path(checkpoint["path"])] == checkpoint["sha256"], checkpoint["path"])
    count = 0
    for folder, entries in evaluation["files"].items():
        for name, expected in entries.items():
            require(hashes[m9 / folder / name] == expected, f"M09-A file changed: {folder}/{name}")
            count += 1
    # Deliberately allowlist the two non-test splits, including their manifests.
    caches = {}
    for split in ("train", "val"):
        expected = train["cache_sha256"][split]
        actual = {name: digest(CACHE / split / name) for name in expected}
        require(actual == expected == evaluation["cache_sha256"][split], f"{split} cache mismatch")
        caches[split] = actual
    return dict(path=str(CLASSICAL), files=len(files), checkpoints=len(checkpoints),
                before_sha256=before, after_sha256=after, matched=True,
                reference_commit=REFERENCE, m08a_evaluation_manifest_sha256=plan,
                m09a_files_compared_to_provenance=count, verified_caches=caches,
                test_v1_cache="Excluded. Only the saved classical results were hashed.")


def test_result(branch, commit):
    test_file = BUILD / f"{branch}-tests.xml"
    suite = ElementTree.parse(test_file).getroot().find("testsuite")
    tests = suite.findall("testcase")
    passed = Counter(t.get("classname") for t in tests
                     if not any(t.find(tag) is not None for tag in ("error", "skipped", "failure")))
    quantum = sum(n for k, n in passed.items() if k.startswith("tests.test_quantum"))
    status = {k: int(suite.get(k)) for k in ("tests", "errors", "failures", "skipped")}
    require(status["tests"] == len(tests) == sum(passed.values()) + status["errors"]
            + status["failures"] + status["skipped"], "Inconsistent pytest totals")
    text = (BUILD / f"{branch}-tests.log").read_text()
    deselected = int(re.search(r"(\d+) deselected", text).group(1))
    return dict(commit=commit, passed=sum(passed.values()), quantum_passed=quantum,
                classical_passed=sum(passed.values()) - quantum, skipped=status["skipped"],
                failed=status["failures"], errors=status["errors"], deselected=deselected,
                passed_by_module=dict(sorted(passed.items())))


def main():
    report = BUILD / "report"
    original = json.loads(git("show", f"{REFERENCE}:results/sf_xl/small/quantum/m06b1/test_results.json"))
    provenance = json.loads((report / "provenance.json").read_text())
    results = {}
    shared = ["src/cosplace_vpr/quantum.py", "requirements-quantum.txt", "scripts/m06b1.py",
              "tests/test_quantum.py", "tests/test_quantum_diagnostics.py"]
    main_sha = (BUILD / "main-commit.txt").read_text().strip()
    for branch, base in PRE_QUANTUM.items():
        commit = (BUILD / f"{branch}-commit.txt").read_text().strip()
        paths = git("ls-tree", "-r", "--name-only", base, "src", "tests", "scripts",
                    "requirements.txt").splitlines()
        git("diff", "--exit-code", base, commit, "--", *paths)
        git("diff", "--exit-code", main_sha, commit, "--", *shared)
        git("merge-base", "--is-ancestor", main_sha, commit)
        if branch != "main":
            require(commit == provenance[branch]["commit"], "Tests and measurements differ")
            module = git("show", f"{commit}:src/cosplace_vpr/quantum_core.py")
            require(f"class {branch.title()}QuantumCore(QuantumCore)" in module, branch)
        else:
            require(not git("ls-tree", commit, "src/cosplace_vpr/quantum_core.py"),
                    "Unexpected branch module on main")
        result = test_result(branch, commit)
        result.update(pre_quantum_commit=base, unchanged_pre_quantum_files=len(paths))
        results[branch] = result
    data = dict(pytest=version("pytest"), selection=original["selection"],
                excluded=original["excluded"], branches=results, identical_shared_files=shared,
                classical_preservation=artifacts(original["classical_preservation"]))
    (report / "test_results.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

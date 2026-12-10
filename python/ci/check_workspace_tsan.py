# SPDX-License-Identifier: BSD-3-Clause

"""One fixed, CPU-only hosted qualification; not a general CI dispatcher."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

CONTROL = "c2e4c0ad7491aa999c7981c9ec14271d202eb1b8"
CANDIDATE = "728016670fbae9548d7dae12025661bb1d661241"
TREE = "24954116de322164cdc5daab658e18e47d30dcca"
OWNER = "src/colmap/mvs/workspace.cc"
FIXTURE = "src/colmap/mvs/workspace_test.cc"
OWNER_SHA256 = (
    "ceddd6281044941504a61085ca05ffd9759ab822a6a6bf67f674e6b9a0ed439a"
)
FIXTURE_SHA256 = (
    "ccb99e2d84e0c9ef2c02e46011bfd3343871486e33106d414d99ef5b5142c299"
)
TARGET = "colmap_mvs_workspace_test"
FILTER = "WorkspaceTests/ParameterizedWorkspaceTests.DuplicateImageNames/0"
ROOT = Path.cwd()
EVIDENCE = ROOT / "evidence"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, value):
    (EVIDENCE / name).write_text(
        json.dumps(value, indent=2) + "\n", encoding="utf-8"
    )


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def run(name, args, seconds, *, env=None, required=True):
    # GNU timeout owns a process group, including cmake/ninja/compiler children.
    with (EVIDENCE / f"{name}.log").open("wb") as log:
        result = subprocess.run(
            ["timeout", "--kill-after=10s", f"{seconds}s", *map(str, args)],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    save(
        f"{name}.json",
        {"argv": list(map(str, args)), "exit": result.returncode},
    )
    if required and result.returncode:
        raise RuntimeError(
            f"{name}: exit {result.returncode}; see retained log"
        )
    return result.returncode


def linked_identities(binary, label):
    run(f"{label}-ldd", ["ldd", binary], 30)
    text = (EVIDENCE / f"{label}-ldd.log").read_text(encoding="utf-8")
    libraries = sorted(
        set(re.findall(r"(?:=>\s+|^\s*)(/\S+)", text, re.MULTILINE))
    )
    save(
        f"{label}-binary.json",
        {
            "executableSHA256": sha256(binary),
            "lddResolvedLibraries": [
                {"path": library, "sha256": sha256(Path(library))}
                for library in libraries
            ],
            "scope": (
                "ldd resolution; test logs retain LD_DEBUG loader output"
            ),
        },
    )


def baseline_diagnostic(text, owner):
    # Require both access stacks at an actual unique_ptr replacement line.
    # A library race merely containing a Workspace ancestor is insufficient.
    locations = [
        index
        for index, line in enumerate(owner.splitlines(), start=1)
        if re.search(
            r"(?:bitmaps_|depth_maps_|normal_maps_)\[image_idx\] =", line
        )
    ]
    current, separator, previous = text.partition("Previous ")
    matched = [
        line
        for line in locations
        if separator
        and re.search(rf"workspace\.cc:{line}(?::\d+)?\b", current)
        and re.search(rf"workspace\.cc:{line}(?::\d+)?\b", previous)
    ]
    return bool(
        matched and "WARNING: ThreadSanitizer: data race" in text
    ), matched


def completed_test(
    exit_code, path, text, count=11, required_name="DuplicateImageNames/0"
):
    if exit_code != 0 or not path.exists():
        return False
    cases = ET.parse(path).findall(".//testcase")
    # Configured halt_on_error/exitcode reject reports; a recovered runtime
    # layout warning is startup behavior, not a project race diagnostic.
    return (
        len(cases) == count
        and any(case.get("name") == required_name for case in cases)
        and not re.search(
            r"WARNING: ThreadSanitizer: data race|FATAL: ThreadSanitizer|"
            r"ThreadSanitizer: CHECK failed",
            text,
        )
        and all(
            case.get("status") == "run"
            and case.get("result") == "completed"
            and not any(
                case.find(tag) is not None
                for tag in ("failure", "error", "skipped")
            )
            for case in cases
        )
    )


def runtime_startup_events(text):
    return [
        line
        for line in text.splitlines()
        if "Re-execing" in line or "memory layout is incompatible" in line
    ]


def main():
    save("state.json", {"state": "preflight", "raceQualification": "pending"})
    assert os.environ.get("OPENIMAGEIO_THREADS") == "1"
    assert git("rev-parse", f"{CANDIDATE}^{{tree}}").decode().strip() == TREE
    assert git("rev-parse", f"{CANDIDATE}^").decode().strip() == CONTROL
    assert set(
        git("diff", "--name-only", CONTROL, CANDIDATE).decode().splitlines()
    ) == {OWNER, FIXTURE}
    owner = git("show", f"{CANDIDATE}:{OWNER}")
    fixture = git("show", f"{CANDIDATE}:{FIXTURE}")
    baseline = git("show", f"{CONTROL}:{OWNER}")
    assert hashlib.sha256(owner).hexdigest() == OWNER_SHA256
    assert hashlib.sha256(fixture).hexdigest() == FIXTURE_SHA256
    save(
        "source.json",
        {
            "controlProduction": CONTROL,
            "candidate": CANDIDATE,
            "candidateTree": TREE,
            "commonFixtureSHA256": FIXTURE_SHA256,
            "baselineFixtureOverlayOnly": FIXTURE,
            "baselineWorkers": 2,
            "candidateDuplicateWorkers": 2,
            "baselineFilter": FILTER,
            "candidateExpectedCases": 11,
            "commonProviderEnvironment": {"OPENIMAGEIO_THREADS": "1"},
        },
    )
    (EVIDENCE / "baseline-workspace.cc").write_bytes(baseline)
    (EVIDENCE / "candidate-workspace.cc").write_bytes(owner)
    (EVIDENCE / "common-workspace_test.cc").write_bytes(fixture)
    work = Path(os.environ["RUNNER_TEMP"]) / "workspace288-tsan"
    work.mkdir(exist_ok=False)
    source, build = work / "source", work / "build"
    source.mkdir()
    archive = work / "source.tar"
    with archive.open("wb") as output:
        subprocess.run(
            ["git", "archive", CANDIDATE], cwd=ROOT, stdout=output, check=True
        )
    with tarfile.open(archive) as source_archive:
        source_archive.extractall(source, filter="data")
    archive.unlink()
    (source / OWNER).write_bytes(baseline)
    run(
        "configure",
        [
            "cmake",
            "-S",
            source,
            "-B",
            build,
            "-GNinja",
            "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "-DCMAKE_C_FLAGS_RELWITHDEBINFO="
            "-O1 -g -DNDEBUG -fno-omit-frame-pointer",
            "-DCMAKE_CXX_FLAGS_RELWITHDEBINFO="
            "-O1 -g -DNDEBUG -fno-omit-frame-pointer",
            "-DTSAN_ENABLED=ON",
            "-DTESTS_ENABLED=ON",
            "-DMVS_ENABLED=ON",
            "-DCUDA_ENABLED=OFF",
            "-DHIP_ENABLED=OFF",
            "-DGUI_ENABLED=OFF",
            "-DOPENGL_ENABLED=OFF",
            "-DONNX_ENABLED=OFF",
            "-DCGAL_ENABLED=OFF",
            "-DCASPAR_ENABLED=OFF",
            "-DLSD_ENABLED=OFF",
            "-DOPENMP_ENABLED=OFF",
            "-DIPO_ENABLED=OFF",
            "-DCCACHE_ENABLED=OFF",
            "-DDOWNLOAD_ENABLED=OFF",
            "-DBLA_VENDOR=OpenBLAS",
        ],
        480,
    )
    shutil.copyfile(build / "CMakeCache.txt", EVIDENCE / "CMakeCache.txt")
    shutil.copyfile(
        build / "compile_commands.json", EVIDENCE / "compile_commands.json"
    )
    run("target-commands", ["ninja", "-C", build, "-t", "commands", TARGET], 30)
    commands = (EVIDENCE / "target-commands.log").read_text(encoding="utf-8")
    selected = [line for line in commands.splitlines() if " -c " in line]
    assert selected and all("-fsanitize=thread" in line for line in selected)
    assert not any("nvcc" in line or "faiss/" in line for line in selected)
    assert any("workspace.cc" in line for line in selected)
    assert any("workspace_test.cc" in line for line in selected)
    save(
        "build-scope.json",
        {
            "target": TARGET,
            "compileCommands": len(selected),
            "allSelectedCommandsTSanInstrumented": True,
        },
    )
    run(
        "baseline-build",
        ["cmake", "--build", build, "--target", TARGET, "--parallel", "2"],
        1440,
    )
    binary = build / "src/colmap/mvs/workspace_test"
    linked_identities(binary, "baseline")
    test_env = dict(os.environ, LD_DEBUG="libs")
    admission_exit = run(
        "provider-admission",
        [
            binary,
            "--gtest_filter=Workspace.ImportPMVSClusterVisibility",
            "--gtest_color=no",
            f"--gtest_output=xml:{EVIDENCE / 'provider-admission.xml'}",
        ],
        120,
        env=test_env,
        required=False,
    )
    admission_log = (EVIDENCE / "provider-admission.log").read_text(
        encoding="utf-8", errors="replace"
    )
    admission_ok = completed_test(
        admission_exit,
        EVIDENCE / "provider-admission.xml",
        admission_log,
        count=1,
        required_name="ImportPMVSClusterVisibility",
    )
    save(
        "provider-admission-result.json",
        {
            "exit": admission_exit,
            "oneCompletedCaseNoSkipsOrBugReports": admission_ok,
            "runtimeStartupEvents": runtime_startup_events(admission_log),
        },
    )
    if not admission_ok:
        save(
            "state.json",
            {
                "state": "provider-admission-blocked",
                "raceQualification": "gap-remains",
                "baselineDuplicateObservationStarted": False,
                "candidateBuildOrTestsStarted": False,
            },
        )
        raise RuntimeError(
            "Provider admission failed; no further qualification"
        )
    baseline_exit = run(
        "baseline-test",
        [
            binary,
            f"--gtest_filter={FILTER}",
            "--gtest_color=no",
            f"--gtest_output=xml:{EVIDENCE / 'baseline.xml'}",
        ],
        120,
        env=test_env,
        required=False,
    )
    text = (EVIDENCE / "baseline-test.log").read_text(
        encoding="utf-8", errors="replace"
    )
    diagnostic, lines = baseline_diagnostic(text, baseline.decode())
    baseline_ok = baseline_exit == 66 and diagnostic
    save(
        "baseline-result.json",
        {
            "exit": baseline_exit,
            "targetedReplacementDiagnosticObserved": baseline_ok,
            "matchedOwnerLines": lines,
            "runtimeStartupEvents": runtime_startup_events(text),
            "claim": "one observation; exact report requires review",
        },
    )
    # Same fixture/support/flags; only the six production lines change.
    (source / OWNER).write_bytes(owner)
    assert sha256(source / OWNER) == OWNER_SHA256
    assert sha256(source / FIXTURE) == FIXTURE_SHA256
    run(
        "candidate-build",
        ["cmake", "--build", build, "--target", TARGET, "--parallel", "2"],
        180,
    )
    linked_identities(binary, "candidate")
    candidate_exit = run(
        "candidate-test",
        [
            binary,
            "--gtest_color=no",
            f"--gtest_output=xml:{EVIDENCE / 'candidate.xml'}",
        ],
        180,
        env=test_env,
        required=False,
    )
    candidate_log = (EVIDENCE / "candidate-test.log").read_text(
        encoding="utf-8", errors="replace"
    )
    candidate_ok = completed_test(
        candidate_exit, EVIDENCE / "candidate.xml", candidate_log
    )
    save(
        "state.json",
        {
            "state": "completed",
            "baselineTargetedDiagnosticObserved": baseline_ok,
            "candidate11CasesNoSkipsOrBugReports": candidate_ok,
            "providerAdmissionOneCasePassed": admission_ok,
            "runtimeStartupEvents": {
                "canary": runtime_startup_events(
                    (EVIDENCE / "startup.log").read_text(
                        encoding="utf-8", errors="replace"
                    )
                ),
                "control": runtime_startup_events(text),
                "candidate": runtime_startup_events(candidate_log),
                "providerAdmission": runtime_startup_events(admission_log),
            },
            "raceQualification": "scoped-result-needs-review"
            if baseline_ok and candidate_ok
            else "gap-remains",
            "limit": "Not general race, scene, GPU or performance proof.",
        },
    )
    if not (baseline_ok and candidate_ok):
        raise RuntimeError(
            "The scoped race qualification remains incomplete; retain all logs"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save(
            "error.json",
            {"error": str(error), "raceQualification": "incomplete"},
        )
        raise

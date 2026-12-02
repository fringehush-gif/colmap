"""Bounded native Windows SIFT qualification; no production workflow changes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "qualification-results"
OUT.mkdir(exist_ok=True)
SOURCES = {
    "official": "8cda37935c654bb5e7599f46675995c783935007",
    "geometry": "f1b6e9424f8d6fa81b330f07a03d5c3ebea443de",
    "nms": "6947373495024bd7fa312968f6cb7b2019893589",
}
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", GLOG_logtostderr="1")
ENV["PATH"] = str(ROOT / "vcpkg_installed/x64-windows-release/bin") + os.pathsep + ENV["PATH"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(label, argv, cwd=ROOT, timeout=3600):
    argv = [str(x) for x in argv]
    start = time.perf_counter()
    record = {"argv": argv, "cwd": str(cwd), "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / (label + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    try:
        with (OUT / (label + ".stdout")).open("wb") as stdout, (OUT / (label + ".stderr")).open("wb") as stderr:
            result = subprocess.run(argv, cwd=cwd, env=ENV, stdout=stdout,
                                    stderr=stderr, timeout=timeout)
        record["exit_code"] = result.returncode
        output = (OUT / (label + ".stdout")).read_text(encoding="utf-8", errors="replace")
        if result.returncode:
            error = (OUT / (label + ".stderr")).read_text(encoding="utf-8", errors="replace")
            print(output[-6000:], error[-6000:], flush=True)
            raise RuntimeError(f"{label}: exit {result.returncode}")
        return output
    finally:
        record["seconds"] = time.perf_counter() - start
        (OUT / (label + ".json")).write_text(json.dumps(record, indent=2) + "\n")
        print(label, record.get("exit_code", "exception"), round(record["seconds"], 3), flush=True)


def build():
    identities = {}
    run("cmake-version", ["cmake", "--version"])
    run("ninja-version", ["ninja", "--version"])
    for arm, commit in SOURCES.items():
        source = ROOT / ("source-" + arm)
        build_dir = ROOT / ("build-" + arm)
        run(arm + "-fetch", ["git", "fetch", "--no-tags", "origin", commit])
        run(arm + "-worktree", ["git", "worktree", "add", "--detach", source, commit])
        if arm == "geometry":
            run(arm + "-apply-braces", ["git", "apply", HERE / "pr102-braces.patch"], source)
            run(arm + "-stage-braces", ["git", "add", "src/colmap/feature/sift_test.cc"], source)
        tree = run(arm + "-tree", ["git", "write-tree"], source).strip()
        identity = {"commit": commit, "production_tree": tree}
        identity["source_hashes"] = {p: sha(source / p) for p in (
            "src/colmap/feature/sift.cc", "src/colmap/feature/sift_test.cc",
            "src/thirdparty/VLFeat/sift.c", "src/thirdparty/VLFeat/covdet.c",
            "vcpkg-configuration.json")}
        for name in ("extract.cc", "dense_oracle.cc"):
            shutil.copyfile(HERE / name, source / ("r6-" + name))
        with (source / "CMakeLists.txt").open("a") as f:
            f.write('\nadd_executable(r6_extract r6-extract.cc)\n'
                    'target_link_libraries(r6_extract PRIVATE colmap_feature colmap_sensor colmap_util)\n'
                    'add_executable(r6_dense_oracle r6-dense_oracle.cc)\n'
                    'target_link_libraries(r6_dense_oracle PRIVATE colmap_vlfeat)\n'
                    'set_target_properties(colmap_feature_sift_test r6_extract r6_dense_oracle\n'
                    '    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${R6_RUNTIME_OUTPUT_DIRECTORY}")\n')
        configure = ["cmake", "-S", source, "-B", build_dir, "-GNinja",
                     "-DCMAKE_MAKE_PROGRAM=ninja", "-DCMAKE_BUILD_TYPE=Release",
                     "-DTESTS_ENABLED=ON", "-DBUILD_SHARED_LIBS=OFF",
                     "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                     "-DCMAKE_TOOLCHAIN_FILE=" + str(ROOT / "vcpkg/scripts/buildsystems/vcpkg.cmake"),
                     "-DVCPKG_TARGET_TRIPLET=x64-windows-release", "-DVCPKG_USE_LEGACY_APPLOCAL=ON",
                     "-DVCPKG_INSTALLED_DIR=" + str(ROOT / "vcpkg_installed"),
                     "-DR6_RUNTIME_OUTPUT_DIRECTORY=" + str(OUT / "bin" / arm)]
        configure += ["-D" + feature + "_ENABLED=OFF" for feature in
                      ("CUDA", "HIP", "GUI", "OPENGL", "CGAL", "MVS", "ONNX", "CASPAR", "DOWNLOAD")]
        run(arm + "-configure", configure, timeout=5400)
        run(arm + "-build", ["cmake", "--build", build_dir, "--parallel", "2", "--target",
                            "colmap_feature_sift_test", "r6_extract", "r6_dense_oracle"], timeout=3600)
        run(arm + "-ctest", ["ctest", "--test-dir", build_dir, "-R", "^feature/sift_test$",
                            "--output-on-failure", "--output-junit", OUT / (arm + "-tests.xml")])
        run(arm + "-dense-oracle", [OUT / "bin" / arm / "r6_dense_oracle.exe"], timeout=600)
        for name in ("CMakeCache.txt", "compile_commands.json", "build.ninja"):
            shutil.copyfile(build_dir / name, OUT / (arm + "-" + name))
        for compiler_file in build_dir.glob("CMakeFiles/*/CMake*C*Compiler.cmake"):
            shutil.copyfile(compiler_file, OUT / (arm + "-" + compiler_file.name))
        identity["executable_sha256"] = sha(OUT / "bin" / arm / "r6_extract.exe")
        identities[arm] = identity
        if arm == "official":
            # Keep an exact official executable for #103, plus the same endpoint
            # correction as #102 for its independent descriptor control.
            control_bin = OUT / "bin/control"
            shutil.copytree(OUT / "bin/official", control_bin)
            sift = source / "src/thirdparty/VLFeat/sift.c"
            text = sift.read_text()
            needle = "  i = (int)vl_floor_d (x) ;\n  r = x - i ;"
            assert text.count(needle) == 1
            sift.write_text(text.replace(needle,
                "  i = (int)vl_floor_d (x) ;\n"
                "  /* The final table entry has no following interpolation sample. */\n"
                "  if (i == EXPN_SZ) return expn_tab [EXPN_SZ] ;\n  r = x - i ;"))
            # The original executable is already copied. Build only the corrected
            # control, then put the original and corrected copies in named folders.
            run("control-build", ["cmake", "--build", build_dir, "--parallel", "2", "--target", "r6_extract"])
            corrected = (OUT / "bin/official/r6_extract.exe").read_bytes()
            original = (control_bin / "r6_extract.exe").read_bytes()
            (OUT / "bin/official/r6_extract.exe").write_bytes(original)
            (control_bin / "r6_extract.exe").write_bytes(corrected)
            identities["control"] = {"parent": commit, "sift_source_sha256": sha(sift),
                                      "executable_sha256": sha(control_bin / "r6_extract.exe"),
                                      "correction": "Only fast_expn final-entry interpolation guard"}
            (OUT / "control-source.patch").write_text(run("control-diff", ["git", "diff", "--", "src/thirdparty/VLFeat/sift.c"], source))
        (OUT / "source-identities.json").write_text(json.dumps(identities, indent=2) + "\n")
    providers = {}
    for directory in (ROOT / "vcpkg_installed/x64-windows-release/bin", OUT / "bin"):
        for path in directory.rglob("*.dll"):
            providers[str(path.relative_to(ROOT))] = sha(path)
    (OUT / "provider-dll-hashes.json").write_text(json.dumps(providers, indent=2) + "\n")
    shutil.copyfile(ROOT / "vcpkg_installed/vcpkg/status", OUT / "vcpkg-status.txt")


def measure():
    spec = json.loads((HERE / "inputs.json").read_text())
    archive = ROOT / "south-building.zip"
    urllib.request.urlretrieve(spec["archive"], archive)
    inputs = ROOT / "photos"
    inputs.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for photo in spec["photos"]:
            content = z.read(photo["member"])
            assert len(content) == photo["bytes"]
            assert hashlib.sha256(content).hexdigest() == photo["sha256"]
            (inputs / Path(photo["member"]).name).write_bytes(content)
    (OUT / "inputs.json").write_text(json.dumps(spec, indent=2) + "\n")
    # Two predeclared balanced cycles; same-arm first/last and middle repeats
    # expose drift. Every warm and timed output is exported and checked.
    sequence = ["official", "geometry", "nms", "control", "control", "nms", "geometry", "official"] * 2
    rows = []
    hashes = {}
    for mode in ("ordinary", "dsp"):
        for photo in spec["photos"]:
            name = Path(photo["member"]).name
            for index, arm in enumerate(sequence):
                label = f"{mode}-{name}-{index:02}-{arm}"
                prefix = OUT / label
                output = run(label, [OUT / "bin" / arm / "r6_extract.exe", inputs / name, mode, prefix], timeout=600)
                records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
                assert len(records) == 2 and records[1]["pass"] == 1
                warm = sha(str(prefix) + "-warm.bin")
                sample = sha(str(prefix) + "-sample.bin")
                assert warm == sample, "Within-process complete output mismatch"
                group = "geometry" if arm in ("geometry", "control") else "nms"
                key = group + "/" + mode + "/" + name
                hashes.setdefault(key, sample)
                assert hashes[key] == sample, "Cross-arm complete output mismatch"
                rows.append(dict(mode=mode, image=name, arm=arm, index=index,
                                 output_sha256=sample, **records[1]))
                (OUT / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")
    summary = {"complete_outputs_equal_within_each_comparison": True,
               "cross_group_outputs_equal": all(hashes["geometry/" + mode + "/" + Path(photo["member"]).name] == hashes["nms/" + mode + "/" + Path(photo["member"]).name] for mode in ("ordinary", "dsp") for photo in spec["photos"]), "source_scope": "#103 vs exact official; #102 vs independently endpoint-corrected official",
               "timing_scope": "Fresh extractor construction, Extract and destruction; decoded input and serialization outside wall timer",
               "pairs": {}}
    for mode in ("ordinary", "dsp"):
        for photo in spec["photos"]:
            name = Path(photo["member"]).name
            selected = [r for r in rows if r["mode"] == mode and r["image"] == name]
            for candidate, control in (("geometry", "control"), ("nms", "official")):
                a = [r["seconds"] for r in selected if r["arm"] == control]
                b = [r["seconds"] for r in selected if r["arm"] == candidate]
                summary["pairs"][f"{mode}/{name}/{candidate}"] = {
                    "control_seconds": a, "candidate_seconds": b,
                    "paired_savings_percent": [100 * (x-y)/x for x,y in zip(a,b)],
                    "control_repeat_range_percent": 100 * (max(a)-min(a))/statistics.median(a),
                    "candidate_repeat_range_percent": 100 * (max(b)-min(b))/statistics.median(b)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    elif sys.argv[1:] == ["measure"]:
        measure()
    else:
        raise SystemExit("Expected build or measure")

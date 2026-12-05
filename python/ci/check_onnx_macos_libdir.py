"""Link against relocated installs made by COLMAP's fetched ONNX staging rules."""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile

BASE = "5b620c8d0fe2927a5840ff2b8207e67cc07f1eab"
CANDIDATE = "72b6280012e1d2fc96bac9cf80aa7776c42eae62"
VERSION = "1.32.0"
ARCHIVE = f"onnxruntime-osx-arm64-{VERSION}"
SHA256 = "f4c693ad2d149b3f1b9d32ff82a481017a3c50a57e2a65f30bd2d631b45433c5"
LIBRARY = f"libonnxruntime.{VERSION}.dylib"
CUSTOM = "vendor/lib"


def run(*args, check=True):
    return subprocess.run(
        args, check=check, text=True, timeout=120,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )


def configure(source, build, *options, check=True):
    return run("cmake", "-S", source, "-B", build,
               "-DCMAKE_BUILD_TYPE=Release", *options, check=check)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_at(revision, file):
    return run("git", "show", f"{revision}:cmake/{file}").stdout


def stage_project(source, revision):
    source.mkdir()
    content = source_at(revision, "FindDependencies.cmake")
    start = content.index("\nif(ONNX_ENABLED)\n    if(FETCH_ONNX)") + 1
    end = content.index("\nif(GUI_ENABLED)\n", start)
    staging = content[start:end]
    assert f'set(ONNX_VERSION "{VERSION}")' in staging and SHA256 in staging
    (source / "Findonnxruntime.cmake").write_text(
        source_at(revision, "Findonnxruntime.cmake"), encoding="utf-8"
    )
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.25)\nproject(ort_stage LANGUAGES NONE)\n"
        "set(ONNX_ENABLED ON)\nset(FETCH_ONNX ON)\nset(IS_MACOS ON)\n"
        "set(CMAKE_OSX_ARCHITECTURES arm64)\nset(COLMAP_FIND_TYPE REQUIRED)\n"
        'list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")\n' + staging,
        encoding="utf-8",
    )


def consumer_project(source):
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.25)\nproject(ort_consumer LANGUAGES CXX)\n"
        'find_package(onnxruntime CONFIG REQUIRED PATHS "${ORT_CONFIG}" NO_DEFAULT_PATH)\n'
        "add_executable(ort_consumer main.cc)\n"
        "target_compile_features(ort_consumer PRIVATE cxx_std_17)\n"
        "target_link_libraries(ort_consumer PRIVATE onnxruntime::onnxruntime)\n"
        'file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/imported.txt" '
        'CONTENT "$<TARGET_FILE:onnxruntime::onnxruntime>")\n',
        encoding="utf-8",
    )
    (source / "main.cc").write_text(
        "#include <onnxruntime_c_api.h>\n"
        "int main() { return OrtGetApiBase() == nullptr; }\n",
        encoding="utf-8",
    )


def install_and_link(source, build, consumer, work, case, libdir, package):
    prefix = work / f"{case}-install"
    installed = work / f"{case}-relocated"
    configure(source, build, f"-DCMAKE_INSTALL_LIBDIR={libdir}",
              f"-DCMAKE_INSTALL_PREFIX={prefix}",
              f"-DFETCHCONTENT_SOURCE_DIR_ONNXRUNTIME={package}",
              "-DFETCHCONTENT_FULLY_DISCONNECTED=ON")
    run("cmake", "--install", build)
    prefix.rename(installed)
    library = installed / libdir / LIBRARY
    consumer_build = work / f"{case}-consumer"
    config = installed / "share/onnxruntime/cmake"
    result = configure(consumer, consumer_build, f"-DORT_CONFIG={config}", check=False)
    if result.returncode:
        # Count only a consumer failure tied to the relocated package metadata.
        assert "references the file" in result.stdout, result.stdout
        assert "but this file does not exist" in result.stdout, result.stdout
        assert str(installed) in result.stdout and LIBRARY in result.stdout, result.stdout
        return {"linked": False, "installedLibraryPresent": library.is_file()}

    selected = Path((consumer_build / "imported.txt").read_text()).resolve(strict=True)
    original = package / "lib" / LIBRARY
    assert selected == library.resolve(strict=True)
    assert digest(selected) == digest(original)
    assert (library.parent / "libonnxruntime.dylib").resolve(strict=True) == selected
    run("cmake", "--build", consumer_build, "--parallel", "1")
    product = consumer_build / "ort_consumer"
    install_name = run("otool", "-D", selected).stdout.splitlines()[1].strip()
    assert install_name in run("otool", "-L", product).stdout
    return {"linked": True, "installLibdir": libdir, "librarySHA256": digest(selected)}


def main():
    assert platform.system() == "Darwin" and platform.machine() == "arm64"
    print(run("cmake", "--version").stdout.splitlines()[0], flush=True)
    with tempfile.TemporaryDirectory(prefix="ort229-") as directory:
        work = Path(directory).resolve()
        archive = work / (ARCHIVE + ".tgz")
        run("curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
            "--max-time", "75", "--output", archive,
            f"https://github.com/colmap/colmap/releases/download/"
            f"deps-onnxruntime-v{VERSION}/{ARCHIVE}.tgz")
        assert digest(archive) == SHA256
        run("tar", "-xzf", archive, "-C", work)
        package = work / ARCHIVE
        consumer = work / "consumer"
        consumer_project(consumer)
        rows = {}
        for role, revision in (("stock", BASE), ("candidate", CANDIDATE)):
            source = work / role
            stage_project(source, revision)
            for tag, initial, other in (("default", "lib", CUSTOM), ("nested", CUSTOM, "lib")):
                build = work / f"{role}-{tag}-build"
                for suffix, libdir in (("fresh", initial), ("switched", other)):
                    case = f"{role}-{tag}-{suffix}"
                    rows[case] = install_and_link(source, build, consumer, work, case, libdir, package)
                    print(json.dumps({case: rows[case]}), flush=True)
        for tag in ("default", "nested"):
            assert rows[f"stock-{tag}-fresh"]["linked"]
            assert rows[f"candidate-{tag}-fresh"]["linked"]
            assert rows[f"candidate-{tag}-switched"]["linked"]
        assert not all(rows[f"stock-{tag}-switched"]["linked"] for tag in ("default", "nested"))
        print("ORT229_RESULT " + json.dumps(
            {"base": BASE, "candidate": CANDIDATE, "archiveSHA256": SHA256, "cases": rows},
            sort_keys=True,
        ), flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(error.stdout)
        raise

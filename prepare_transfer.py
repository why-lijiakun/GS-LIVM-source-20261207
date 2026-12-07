"""Relocate build paths in an extracted cc7626c source tree."""
import argparse
import os
from pathlib import Path


def prepare(checkout):
    sophus = checkout / "third_party/sophus-a621ff-install"
    for name in ["include/sophus/se3.h", "lib/libSophus.so"]:
        if not (sophus / name).is_file():
            raise FileNotFoundError(sophus / name)
    packages = ("FAST-LIVO2", "rpg_vikit/vikit_common", "rpg_vikit/vikit_ros", "GS-LIVM")
    edits = []
    for package in packages:
        cmake = checkout / "src" / package / "CMakeLists.txt"
        contents = cmake.read_text()
        relative = Path(os.path.relpath(sophus, cmake.parent)).as_posix()
        local = "${CMAKE_CURRENT_SOURCE_DIR}/" + relative
        updated = contents.replace("/home/ljk/ljk/third_party/sophus-a621ff-install", local)
        updated = updated.replace("/home/ljk/micromamba/envs/GS-LIVM/include", "$ENV{CONDA_PREFIX}/include")
        if package == "GS-LIVM":
            setting = f'set(SOPHUS_INCLUDE_DIR "{local}/include" CACHE PATH "Bundled Sophus headers")'
            if setting not in updated:
                if "find_package(Sophus REQUIRED)" not in updated:
                    raise ValueError(f"Unrecognized build file: {cmake}")
                updated = updated.replace("find_package(Sophus REQUIRED)", setting + "\nfind_package(Sophus REQUIRED)")
        elif local not in updated:
            raise ValueError(f"Unrecognized Sophus paths: {cmake}")
        if contents != updated:
            edits.append((cmake, updated))
    for cmake, contents in edits:
        cmake.write_text(contents)
        print(cmake)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    prepare(parser.parse_args().checkout.resolve())

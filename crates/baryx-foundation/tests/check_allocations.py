"""Run from the workspace root. Link the existing allocator without a reverse Cargo edge."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    result = subprocess.run(
        ["cargo", "build", "--locked", "-p", "baryx-core", "--all-features", "--message-format=json"],
        stdout=subprocess.PIPE, check=True, text=True, encoding="utf-8",
    )
    libs = {}
    for line in result.stdout.splitlines():
        msg = json.loads(line)
        if msg["reason"] == "compiler-artifact":
            for filename in msg["filenames"]:
                if filename.endswith((".rlib", ".dll", ".so", ".dylib")):
                    libs[msg["target"]["name"]] = Path(filename)
    deps = libs["baryx_core"].parent
    search = [f"-Ldependency={path}" for path in sorted({lib.parent for lib in libs.values()})]
    output = deps / ("bvh_allocations.exe" if sys.platform == "win32" else "bvh_allocations")
    source = Path(__file__).parent / "support" / "allocations.rs"
    subprocess.run([
        "rustc", "--edition=2024", str(source), *search,
        "--extern", f"baryx_foundation={libs['baryx_foundation']}",
        "--extern", f"baryx_core={libs['baryx_core']}", "-o", str(output),
    ], check=True)
    subprocess.run([str(output)], check=True)


if __name__ == "__main__":
    main()

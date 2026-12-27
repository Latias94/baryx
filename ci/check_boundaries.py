#!/usr/bin/env python3
"""Mechanical boundary and invariant gate for the Baryx workspace (ADR-0001..0008).

Uses the Python 3.11+ standard library only.
Exits non-zero on any Enforced violation; prints Measured warnings without failing.
"""

from __future__ import annotations

import pathlib
import re
import sys

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11 fallback
    tomllib = None

ROOT = pathlib.Path(__file__).resolve().parent.parent

ALLOWED_INTERNAL_DEPS: dict[str, set[str]] = {
    "verim": set(),
    "baryx-foundation": {"verim"},
    "baryx-core": {"baryx-foundation"},
    "baryx-geom2d": {"baryx-foundation"},
    "baryx-geom3d": {"baryx-foundation"},
    "baryx-2d": {"baryx-foundation", "baryx-core", "baryx-geom2d"},
    "baryx-3d": {"baryx-foundation", "baryx-core", "baryx-geom3d"},
    "baryx-character": {"baryx-foundation", "baryx-core", "baryx-geom2d", "baryx-geom3d", "baryx-2d", "baryx-3d"},
    "baryx-vehicle": {"baryx-foundation", "baryx-core", "baryx-geom3d", "baryx-3d"},
    "baryx-ragdoll": {"baryx-foundation", "baryx-core", "baryx-geom3d", "baryx-3d"},
    "baryx-vhacd": {"baryx-foundation", "baryx-geom3d"},
    "baryx-softbody": {"baryx-foundation", "baryx-core", "baryx-geom3d", "baryx-3d"},
    "baryx": {
        "verim",
        "baryx-foundation",
        "baryx-core",
        "baryx-2d",
        "baryx-3d",
        "baryx-character",
        "baryx-vehicle",
        "baryx-ragdoll",
        "baryx-vhacd",
        "baryx-softbody",
    },
}

CORE_CRATES: set[str] = {
    "verim",
    "baryx-foundation",
    "baryx-core",
    "baryx-geom2d",
    "baryx-geom3d",
    "baryx-2d",
    "baryx-3d",
    "baryx-vhacd",
}

BANNED_EXTERNAL_DEPS: set[str] = {
    "nalgebra",
    "simba",
    "glamx",
    "bevy_ecs",
    "openssl-sys",
}

NO_STD_CRATES: list[pathlib.Path] = [
    ROOT / "src" / "lib.rs",
    ROOT / "crates" / "verim" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-foundation" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-core" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-geom2d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-geom3d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-2d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-3d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-character" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-vehicle" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-ragdoll" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-vhacd" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-softbody" / "src" / "lib.rs",
]

FORBID_UNSAFE_LIB_FILES: list[pathlib.Path] = [
    ROOT / "src" / "lib.rs",
    ROOT / "crates" / "baryx-foundation" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-geom2d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-geom3d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-2d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-3d" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-character" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-vehicle" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-ragdoll" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-vhacd" / "src" / "lib.rs",
    ROOT / "crates" / "baryx-softbody" / "src" / "lib.rs",
    ROOT / "tools" / "solver-lab" / "src" / "lib.rs",
    ROOT / "bench" / "src" / "lib.rs",
]

UNSAFE_ALLOWED_PREFIXES: tuple[str, ...] = (
    "crates/verim/src/simd/",
    "crates/verim/src/simd.rs",
    "crates/verim/src/fp_guard/",
    "crates/verim/src/fp_guard.rs",
    "crates/verim/tests/allocations.rs",
    "crates/baryx-core/src/disjoint/",
    "crates/baryx-core/src/disjoint.rs",
)

MAX_CORE_DAG_DEPTH = 3


def parse_toml(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if tomllib is not None:
        return tomllib.loads(raw.decode("utf-8"))
    raise RuntimeError("Python 3.11+ with tomllib is required to run check_boundaries.py")


def rel(path: pathlib.Path) -> str:
    return path.relative_to(ROOT).as_posix()


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", src)


def dependency_package(name: str, dependency: str | dict, workspace_deps: dict) -> str:
    if isinstance(dependency, dict) and dependency.get("workspace"):
        dependency = workspace_deps[name]
    return dependency.get("package", name) if isinstance(dependency, dict) else name


def check_crate_dag(errors: list[str]) -> None:
    root_manifest = ROOT / "Cargo.toml"
    root = parse_toml(root_manifest)
    workspace_deps = root["workspace"]["dependencies"]
    manifests = [root_manifest, *sorted((ROOT / "crates").glob("*/Cargo.toml"))]
    graph: dict[str, set[str]] = {}

    for manifest in manifests:
        data = root if manifest == root_manifest else parse_toml(manifest)
        pkg_name = data["package"]["name"]
        publish_deps: set[str] = set()
        dev_deps: set[str] = set()
        for table in [data, *data.get("target", {}).values()]:
            for kind in ("dependencies", "build-dependencies", "dev-dependencies"):
                group = dev_deps if kind == "dev-dependencies" else publish_deps
                for name, dependency in table.get(kind, {}).items():
                    group.add(dependency_package(name, dependency, workspace_deps))

        # Test dependencies obey the same boundaries but do not order releases.
        deps = publish_deps | dev_deps
        internal = {d for d in deps if d in {"baryx", "verim"} or d.startswith("baryx-")}
        graph[pkg_name] = internal & publish_deps

        if pkg_name not in ALLOWED_INTERNAL_DEPS:
            errors.append(f"[DAG] unexpected workspace crate `{pkg_name}` in {rel(manifest)}")
            continue

        disallowed_internal = internal - ALLOWED_INTERNAL_DEPS[pkg_name]
        if disallowed_internal:
            errors.append(
                f"[DAG] `{pkg_name}` has forbidden internal dependencies: {sorted(disallowed_internal)}"
            )

        banned = deps & BANNED_EXTERNAL_DEPS
        if banned:
            errors.append(f"[DEPS] `{pkg_name}` depends on banned crates: {sorted(banned)}")

    def depth(node: str, trail: set[str]) -> int:
        if node in trail:
            errors.append(f"[DAG] dependency cycle detected involving `{node}`")
            return 99
        children = graph.get(node, set())
        if not children:
            return 0
        return 1 + max(depth(child, trail | {node}) for child in children)

    for crate in graph:
        d = depth(crate, set())
        limit = MAX_CORE_DAG_DEPTH if crate in CORE_CRATES else MAX_CORE_DAG_DEPTH + 2
        if d > limit:
            errors.append(
                f"[DAG] `{crate}` dependency depth is {d}, exceeding max {limit}"
            )


def check_no_std_and_forbid_unsafe(errors: list[str]) -> None:
    for path in NO_STD_CRATES:
        text = strip_comments(path.read_text(encoding="utf-8"))
        if "#![no_std]" not in text:
            errors.append(f"[NO_STD] missing `#![no_std]` in {rel(path)}")

    for path in FORBID_UNSAFE_LIB_FILES:
        text = strip_comments(path.read_text(encoding="utf-8"))
        if "#![forbid(unsafe_code)]" not in text:
            errors.append(f"[UNSAFE] missing `#![forbid(unsafe_code)]` in {rel(path)}")


def check_verim_dependencies(errors: list[str]) -> None:
    manifest = parse_toml(ROOT / "crates" / "verim" / "Cargo.toml")
    workspace_deps = parse_toml(ROOT / "Cargo.toml")["workspace"]["dependencies"]
    for table in [manifest, *manifest.get("target", {}).values()]:
        for kind in ("dependencies", "build-dependencies", "dev-dependencies"):
            for name, dependency in table.get(kind, {}).items():
                if isinstance(dependency, dict):
                    if (kind == "dependencies" and name in {"bytemuck", "glam", "serde"}
                            and dependency_package(name, dependency, workspace_deps) == name
                            and dependency.get("optional") is True):
                        continue
                errors.append(f"[DEPS] verim only allows optional bytemuck, glam and serde ({kind}: {name})")


def check_source_invariants(errors: list[str]) -> None:
    unsafe_re = re.compile(r"\bunsafe\s*(\{|fn\b|impl\b|trait\b)")
    cfg_dim_re = re.compile(r'feature\s*=\s*"dim[23]"')
    verim_heap_re = re.compile(
        r"\b(?:Vec|Box|String|extern\s+crate\s+alloc|std\s*::\s*alloc)\b|\bvec\s*!"
    )
    forbidden_tokens: list[tuple[re.Pattern[str], str]] = [
        (re.compile(r"\bprocess::abort\b"), "library code must not call process::abort"),
        (re.compile(r"\bmem::forget\b"), "library code must not call mem::forget"),
        (re.compile(r"\bpub\s+mod\s+__private\b"), "forbidden `pub mod __private` escape hatch"),
    ]

    rs_files = list((ROOT / "src").rglob("*.rs")) + list((ROOT / "crates").rglob("*.rs"))
    for path in sorted(rs_files):
        rpath = rel(path)
        raw = path.read_text(encoding="utf-8")
        code = strip_comments(raw)

        if rpath.startswith("crates/verim/src/") and (heap := verim_heap_re.search(code)):
            errors.append(f"[ALLOC] verim must not use heap allocation: {heap.group()} ({rpath})")

        if cfg_dim_re.search(code):
            errors.append(f"[DIM_SPLIT] forbidden `dim2`/`dim3` feature cfg in {rpath}")

        if unsafe_re.search(code):
            if not any(rpath == p or (p.endswith("/") and rpath.startswith(p)) for p in UNSAFE_ALLOWED_PREFIXES):
                errors.append(
                    f"[UNSAFE] `unsafe` outside allowlisted modules in {rpath} "
                    f"(allowed: {', '.join(UNSAFE_ALLOWED_PREFIXES)})"
                )

        for pat, msg in forbidden_tokens:
            if pat.search(code):
                errors.append(f"[HYGIENE] {msg} ({rpath})")


def check_governance_configs(errors: list[str]) -> None:
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    if "/repo-ref" not in gitignore:
        errors.append("[PRIVACY] `.gitignore` must ignore `/repo-ref`")

    clippy = parse_toml(ROOT / "clippy.toml")
    disallowed_methods = {entry["path"] for entry in clippy.get("disallowed-methods", [])}
    disallowed_types = {entry["path"] for entry in clippy.get("disallowed-types", [])}
    for req_method in ("f32::min", "f32::max", "f32::mul_add", "f32::sin", "f32::atan2"):
        if req_method not in disallowed_methods:
            errors.append(f"[DETERMINISM] clippy.toml missing disallowed method `{req_method}`")
    for req_type in ("std::collections::HashMap", "std::collections::HashSet"):
        if req_type not in disallowed_types:
            errors.append(f"[DETERMINISM] clippy.toml missing disallowed type `{req_type}`")

    deny = parse_toml(ROOT / "deny.toml")
    denied_crates = {entry["name"] for entry in deny.get("bans", {}).get("deny", [])}
    for req_ban in ("nalgebra", "simba", "glamx", "bevy_ecs"):
        if req_ban not in denied_crates:
            errors.append(f"[DEPS] deny.toml missing banned crate `{req_ban}`")


def check_docs_and_privacy(errors: list[str], warnings: list[str]) -> None:
    agents = ROOT / "AGENTS.md"
    agent_lines = agents.read_text(encoding="utf-8").splitlines()
    if len(agent_lines) > 150:
        errors.append(f"[DOCS] AGENTS.md is {len(agent_lines)} lines (hard max 150)")
    elif len(agent_lines) > 100:
        warnings.append(f"[DOCS] AGENTS.md is {len(agent_lines)} lines (target <= 100)")

    adr_dir = ROOT / "docs" / "adr"
    adr_index = (adr_dir / "README.md").read_text(encoding="utf-8")
    for adr in sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md")):
        if adr.name not in adr_index:
            errors.append(f"[DOCS] ADR `{adr.name}` is not indexed in docs/adr/README.md")
        lines = len(adr.read_text(encoding="utf-8").splitlines())
        if lines > 150:
            warnings.append(f"[DOCS] ADR `{adr.name}` is {lines} lines (target <= 150)")

    privacy_re = re.compile(r"([A-Za-z]:\\(?:Users|_agent-scratch|_repo-ref)|/Users/|100\.\d+\.\d+\.\d+)")
    scan_paths = (
        [ROOT / name for name in ("AGENTS.md", "ARCHITECTURE.md", "README.md", "Cargo.toml", ".github/workflows/ci.yml")]
        + list((ROOT / "docs").rglob("*.md"))
        + list((ROOT / "src").rglob("*.rs"))
        + list((ROOT / "crates").rglob("*.rs"))
    )
    for path in scan_paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if privacy_re.search(text):
            errors.append(f"[PRIVACY] host-specific path or private IP leaked in {rel(path)}")


def extract_impl_pub_fns(paths: list[pathlib.Path], type_patterns: list[str]) -> set[str]:
    """Extract inherent `pub [const] fn` names from impl blocks matching `type_patterns`."""
    fns: set[str] = set()
    compiled = [re.compile(pat) for pat in type_patterns]
    fn_re = re.compile(r"\bpub\s+(?:const\s+)?fn\s+([a-zA-Z0-9_]+)\b")
    for path in paths:
        if not path.is_file():
            continue
        code = strip_comments(path.read_text(encoding="utf-8"))
        idx = 0
        n = len(code)
        while idx < n:
            m = re.search(r"\bimpl\b[^{;]*\{", code[idx:])
            if not m:
                break
            header = m.group(0)
            block_start = idx + m.end()
            depth = 1
            i = block_start
            while i < n and depth > 0:
                ch = code[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                i += 1
            body = code[block_start : i - 1]
            idx = i
            if re.search(r"\bfor\b", header):
                continue
            if not any(pat.search(header) for pat in compiled):
                continue
            bdepth = 0
            j = 0
            mbody = len(body)
            while j < mbody:
                c = body[j]
                if c == "{":
                    bdepth += 1
                    j += 1
                elif c == "}":
                    bdepth -= 1
                    j += 1
                elif bdepth == 0:
                    fm = fn_re.match(body, j)
                    if fm:
                        fns.add(fm.group(1))
                        j = fm.end()
                    else:
                        j += 1
                else:
                    j += 1
    return fns


def check_2d_3d_symmetry(errors: list[str]) -> None:
    allowlist_path = ROOT / "ci" / "symmetry_allowlist.toml"
    if not allowlist_path.is_file():
        errors.append("[SYMMETRY] missing ci/symmetry_allowlist.toml")
        return
    allow = parse_toml(allowlist_path)

    families: list[
        tuple[
            str,
            tuple[str, str],
            list[pathlib.Path],
            list[str],
            list[pathlib.Path],
            list[str],
        ]
    ] = [
        (
            "world",
            ("only_2d", "only_3d"),
            list((ROOT / "crates" / "baryx-2d" / "src").rglob("*.rs")),
            [r"\bWorld2d\b"],
            list((ROOT / "crates" / "baryx-3d" / "src").rglob("*.rs")),
            [r"\bWorld3dCore\b", r"\bWorld3d\b"],
        ),
        (
            "character_virtual",
            ("only_2d", "only_3d"),
            list((ROOT / "crates" / "baryx-character" / "src" / "d2").rglob("*.rs"))
            + [ROOT / "crates" / "baryx-character" / "src" / "lib.rs"],
            [r"\bCharacterVirtual2d\b", r"\$controller\b"],
            list((ROOT / "crates" / "baryx-character" / "src" / "d3").rglob("*.rs"))
            + [ROOT / "crates" / "baryx-character" / "src" / "lib.rs"],
            [r"\bCharacterVirtual3d\b", r"\$controller\b"],
        ),
        (
            "delta_encoder",
            ("only_2d", "only_3d"),
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaEncoder2d\b"],
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaEncoder3dCore\b"],
        ),
        (
            "delta_decoder",
            ("only_2d", "only_3d"),
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaDecoder2d\b"],
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaDecoder3dCore\b"],
        ),
        (
            "world_recorder",
            ("only_2d", "only_3d"),
            list((ROOT / "src" / "recording" / "d2").rglob("*.rs")),
            [r"\bWorldRecorder2d\b"],
            list((ROOT / "src" / "recording" / "d3").rglob("*.rs")),
            [r"\bWorldRecorder3dCore\b", r"\bWorldRecorder3d\b"],
        ),
        (
            "world_replayer",
            ("only_2d", "only_3d"),
            list((ROOT / "src" / "recording" / "d2").rglob("*.rs")),
            [r"\bWorldReplayer2d\b"],
            list((ROOT / "src" / "recording" / "d3").rglob("*.rs")),
            [r"\bWorldReplayer3dCore\b", r"\bWorldReplayer3d\b"],
        ),
        (
            "delta_encoder_2d_f64",
            ("only_f32", "only_f64"),
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaEncoder2d\b"],
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaEncoder2dF64\b"],
        ),
        (
            "delta_decoder_2d_f64",
            ("only_f32", "only_f64"),
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaDecoder2d\b"],
            [ROOT / "src" / "delta.rs"],
            [r"\bDeltaDecoder2dF64\b"],
        ),
        (
            "world_recorder_2d_f64",
            ("only_f32", "only_f64"),
            list((ROOT / "src" / "recording" / "d2").rglob("*.rs")),
            [r"\bWorldRecorder2d\b"],
            list((ROOT / "src" / "recording" / "d2").rglob("*.rs")),
            [r"\bWorldRecorder2dF64\b"],
        ),
        (
            "world_replayer_2d_f64",
            ("only_f32", "only_f64"),
            list((ROOT / "src" / "recording" / "d2").rglob("*.rs")),
            [r"\bWorldReplayer2d\b"],
            list((ROOT / "src" / "recording" / "d2").rglob("*.rs")),
            [r"\bWorldReplayer2dF64\b"],
        ),
    ]

    for family, (key_a, key_b), paths_a, pats_a, paths_b, pats_b in families:
        cfg = allow.get(family)
        if not isinstance(cfg, dict):
            errors.append(f"[SYMMETRY] missing `[{family}]` section in ci/symmetry_allowlist.toml")
            continue
        fns_a = extract_impl_pub_fns(paths_a, pats_a)
        fns_b = extract_impl_pub_fns(paths_b, pats_b)
        if not fns_a or not fns_b:
            errors.append(
                f"[SYMMETRY] extractor found empty method set for `{family}` (A={len(fns_a)}, B={len(fns_b)})"
            )
            continue

        actual_a = fns_a - fns_b
        actual_b = fns_b - fns_a
        allowed_a = set(cfg.get(key_a, []))
        allowed_b = set(cfg.get(key_b, []))

        unlisted_a = sorted(actual_a - allowed_a)
        unlisted_b = sorted(actual_b - allowed_b)
        stale_a = sorted(allowed_a - actual_a)
        stale_b = sorted(allowed_b - actual_b)

        if unlisted_a:
            errors.append(
                f"[SYMMETRY] `{family}.{key_a}` has undocumented asymmetric pub fn(s): {unlisted_a} "
                f"(mirror across dimensions or document in ci/symmetry_allowlist.toml)"
            )
        if unlisted_b:
            errors.append(
                f"[SYMMETRY] `{family}.{key_b}` has undocumented asymmetric pub fn(s): {unlisted_b} "
                f"(mirror across dimensions or document in ci/symmetry_allowlist.toml)"
            )
        if stale_a:
            errors.append(
                f"[SYMMETRY] `{family}.{key_a}` has stale allowlist entry/entries: {stale_a} "
                f"(remove from ci/symmetry_allowlist.toml)"
            )
        if stale_b:
            errors.append(
                f"[SYMMETRY] `{family}.{key_b}` has stale allowlist entry/entries: {stale_b} "
                f"(remove from ci/symmetry_allowlist.toml)"
            )


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    check_crate_dag(errors)
    check_no_std_and_forbid_unsafe(errors)
    check_verim_dependencies(errors)
    check_source_invariants(errors)
    check_governance_configs(errors)
    check_docs_and_privacy(errors, warnings)
    check_2d_3d_symmetry(errors)

    for warn in warnings:
        print(f"WARN: {warn}")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(f"\ncheck_boundaries.py FAILED with {len(errors)} error(s).", file=sys.stderr)
        return 1

    print("check_boundaries.py OK (0 errors, {} warning(s)).".format(len(warnings)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

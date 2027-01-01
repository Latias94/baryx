#!/usr/bin/env python3
"""Mechanical boundary and invariant gate for the Baryx workspace.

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

MAX_PROD_FILE_LINES = 1500
# Shrink these ceilings as modules are split. New production files get no exceptions.
FILE_SIZE_ALLOWLIST = {
    "crates/baryx-3d/src/world/solver/batch.rs": 1911,
}


def check_production_file_sizes(errors: list[str]) -> None:
    """Count complete production files, including inline tests in mixed modules."""
    for root in (ROOT / "crates", ROOT / "src"):
        for path in sorted(root.rglob("*.rs")):
            rel = path.relative_to(ROOT)
            if "tests" in rel.parts or path.stem == "tests" or path.stem.endswith("_tests"):
                continue
            name = rel.as_posix()
            limit = FILE_SIZE_ALLOWLIST.get(name, MAX_PROD_FILE_LINES)
            lines = len(path.read_bytes().splitlines())
            if lines > limit:
                errors.append(f"[FILE_SIZE] `{name}` has {lines} lines (limit {limit}). Split the module.")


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


_RUST_TOKEN_RE = re.compile(
    r"//[^\n]*"
    r"|/\*"
    r'|(?<![A-Za-z0-9_])(?:b|c)?r(#*)"[\s\S]*?"\1'
    r'|(?<![A-Za-z0-9_])(?:b|c)?"(?:\\[\s\S]|[^"\\])*"'
    r"|(?<![A-Za-z0-9_])b'(?:\\.|[^'\\])*'"
    r"|'(?:\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]+\}|.)|[^'\\\n])'",
)


def sanitize_rust(src: str, *, keep_wire_tag: bool = False) -> str:
    """Single-pass C-speed Rust lexical sanitizer.

    Blanks `//` line comments, nested `/* ... */` block comments, normal/byte/C
    string literals, raw string literals (`r#"..."#`, `br#"..."#`), and char/byte
    literals (`'{'`, `b'{'`) while preserving newlines and Rust lifetimes (`'a`).
    """
    out: list[str] = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _RUST_TOKEN_RE.search(src, pos)
        if not m:
            out.append(src[pos:])
            break
        start, end = m.span()
        if start > pos:
            out.append(src[pos:start])
        tok = m.group(0)
        if tok == "/*":
            depth = 1
            i = end
            while i < n and depth > 0:
                nxt_open = src.find("/*", i)
                nxt_close = src.find("*/", i)
                if nxt_close < 0:
                    i = n
                    break
                if nxt_open >= 0 and nxt_open < nxt_close:
                    depth += 1
                    i = nxt_open + 2
                else:
                    depth -= 1
                    i = nxt_close + 2
            seg = src[start:i]
            out.append("".join("\n" if ch == "\n" else " " for ch in seg))
            pos = i
        elif keep_wire_tag and tok == 'b"EEXT"':
            # Keep only the retired wire tag visible to the production source gate.
            out.append(tok)
            pos = end
        else:
            if "\n" in tok:
                out.append("".join("\n" if ch == "\n" else " " for ch in tok))
            else:
                out.append(" " * (end - start))
            pos = end
    return "".join(out)


def strip_comments(src: str) -> str:
    return sanitize_rust(src, keep_wire_tag=True)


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
    library = re.compile(r"^(?:crates/[^/]+/)?src/")
    extensions = re.compile(r"^crates/baryx-(?:character|vehicle|ragdoll|softbody)/src/")
    retired = re.compile(r'\b(?:SpinLock|WorldExtension|EEXT)\b|b"EEXT"')
    visit_shapes = re.compile(r"\.visit_shapes\s*\(")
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

        if library.match(rpath):
            production = _strip_cfg_test_items(code)
            if (rpath.startswith("crates/") and "tests" not in rpath.split("/")
                    and path.stem != "tests" and not path.stem.endswith("_tests")):
                check_simd_closures(production, rpath, errors)
            for token in sorted(set(retired.findall(production))):
                errors.append(f"[OWNERSHIP] retired {token} in {rpath} (ADR-0021)")
            if extensions.match(rpath) and visit_shapes.search(production):
                errors.append(f"[OWNERSHIP] use O(1) shape_owner instead of visit_shapes in {rpath}")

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

    wave_test_re = re.compile(r"(?i)(?:^|/)[^/]*wave\d+")
    test_rs_files = list((ROOT / "tests").rglob("*.rs")) + [
        p for d in (ROOT / "crates").glob("*/tests") for p in d.rglob("*.rs")
    ]
    for path in sorted(test_rs_files):
        rpath = rel(path)
        if wave_test_re.search(rpath):
            errors.append(f"[HYGIENE] temporary milestone wave name in test path `{rpath}`; use a domain name")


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
        [ROOT / name for name in ("AGENTS.md", "ARCHITECTURE.md", "README.md", "Cargo.toml")]
        + list((ROOT / ".github" / "workflows").glob("*.yml"))
        + list((ROOT / "docs").rglob("*.md"))
        + list((ROOT / "src").rglob("*.rs"))
        + list((ROOT / "tests").rglob("*.rs"))
        + list((ROOT / "examples").rglob("*.rs"))
        + list((ROOT / "crates").rglob("*.rs"))
        + list((ROOT / "bench" / "src").rglob("*.rs"))
        + list((ROOT / "tools").rglob("*.rs"))
        + list((ROOT / "website" / "wasm-demo" / "src").rglob("*.rs"))
    )
    for path in scan_paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if privacy_re.search(text):
            errors.append(f"[PRIVACY] host-specific path or private IP leaked in {rel(path)}")


def _find_matching(code: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching closing delimiter for `open_idx`, or `len(code)`."""
    depth = 1
    i = open_idx + 1
    n = len(code)
    while i < n and depth > 0:
        c = code[i]
        if open_ch == "<":
            if c == ";":
                return n
            if c in "([{":
                i = _find_matching(code, i, c, {"(": ")", "[": "]", "{": "}"}[c]) + 1
                continue
        if c == open_ch:
            depth += 1
        elif c == close_ch and (close_ch != ">" or code[i - 1] != "-"):
            depth -= 1
        i += 1
    return i - 1 if depth == 0 else n


def _is_cfg_test_attr(attr_text: str) -> bool:
    """Return True if an attribute like `#[cfg(test)]` or `#[cfg(all(test, ...))]` gates on `test`."""
    compact = re.sub(r"\s+", "", attr_text)
    if not compact.startswith("#[cfg("):
        return False
    # A negated or optional test predicate can still compile in production.
    if compact == "#[cfg(test)]":
        return True
    if not compact.startswith("#[cfg(all("):
        return False
    depth = 0
    for token in re.findall(r"\w+|[()]", compact[len("#[cfg(all("):]):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and token == "test":
            return True
    return False


def _strip_cfg_test_items(code: str) -> str:
    """Blank test items and fields without moving any source locations."""
    if "test" not in code:
        return code
    out = []
    pos = i = 0
    n = len(code)
    while (i := code.find("#[", i)) >= 0:
        # Keep sibling attributes together so an inline attribute on a removed
        # function cannot accidentally transfer to its production successor.
        start = i
        test = False
        while code.startswith("#[", i):
            end = _find_matching(code, i + 1, "[", "]") + 1
            attr = code[i:end]
            test |= _is_cfg_test_attr(attr) or bool(re.fullmatch(r"#\[\s*test\s*\]", attr))
            i = end
            while i < n and code[i].isspace():
                i += 1
        if not test:
            continue
        # A comma in a where clause is not a field/variant separator.
        item = re.match(r"(?:(?:pub(?:\([^)]*\))?|unsafe|async|const)\s+)*"
                        r"(?:fn|struct|enum|trait|impl|type)\b", code[i:])
        initializer = False
        while i < n:
            ch = code[i]
            if ch == "=":
                initializer = True
            if ch in "})" or (ch == "," and not item):
                break
            if ch == "{":
                i = _find_matching(code, i, "{", "}") + 1
                if initializer:
                    continue
                break
            if ch == ";":
                i += 1
                break
            generic = ch == "<" and (code[start:i].rstrip().endswith("::") or
                                     (not initializer and (item or ":" in code[start:i])))
            if ch in "([" or generic:
                close = {"(": ")", "[": "]", "<": ">"}[ch]
                match = _find_matching(code, i, ch, close)
                i = match + 1 if match < n else i + 1
            else:
                i += 1
        out.extend((code[pos:start], re.sub(r"[^\n]+", lambda m: " " * len(m[0]), code[start:i])))
        pos = i
    return "".join(out) + code[pos:]


# Only tokenize candidate files. The source pass already blanks literals,
# comments and test-only items, retaining offsets for diagnostics.
_TRAVERSALS = {"visit_contacts", "visit_wide", "for_each_batch_io", "for_each_batch_b_only_io", "for_each_batch"}
_ADAPTERS = {"map", "then", "and_then", "map_or", "any", "all", "fold", "for_each", "from_fn"}
_SIMD_TOKEN = re.compile(r"\w+|::|->|=>|==|!=|\S")
_WIDE_SCOPE = re.compile(r"\b(?:Simd|Simd64|SimdDispatch|Simd64Kernel|target_feature)\b")
_WIDE_BOUND = re.compile(r"(?: : | \+ | impl )(?::: )?(?:\w+ :: )*Simd(?:64)?\b")
_VECTOR_TYPE = re.compile(r"\b(?:\w+ :: (?:F32s|U32s|F64s|U64s|Mask(?:64)?)\b|[XVM] < \w+ >|FullMass\b|IsoMass\b)")
_SCALAR_RESULT = {"lanes", "to_lanes", "store_lanes", "bitmask", "any_true", "all_true", "to_array"}


class _SimdScan:
    """Small lexical check for code that could escape a target-feature boundary."""

    def __init__(self, code: str, path: str, errors: list[str]):
        self.code, self.path, self.errors = code, path, errors
        self.vector_functions = set()
        self.t = []
        self.offset = []
        self.pair = {}
        self.parent = []
        stack = []
        for i, match in enumerate(_SIMD_TOKEN.finditer(code)):
            tok = match[0]
            self.t.append(tok)
            self.offset.append(match.start())
            self.parent.append(stack[-1] if stack else -1)
            if tok in ("(", "[", "{"):
                stack.append(i)
            elif tok in (")", "]", "}") and stack:
                start = stack.pop()
                self.pair[start] = i
                self.pair[i] = start

    def report(self, i: int, rule: str, message: str) -> None:
        line = self.code.count("\n", 0, self.offset[i]) + 1
        self.errors.append(f"[SIMD_CLOSURE] {self.path}:{line}: {rule} {message}")

    def until(self, i: int, end: int, stops: set[str], *, header: bool = False) -> int:
        """Skip balanced groups, including generic lists but not comparisons."""
        depth = 0
        while i < end:
            tok = self.t[i]
            if not depth and tok in stops:
                break
            if tok == "<" and (header or depth or self.t[i - 1] == "::"):
                depth += 1
            elif tok == ">" and depth:
                depth -= 1
            elif tok in ("(", "[", "{"):
                i = self.pair.get(i, end)
            i += 1
        return min(i, end)

    def attributes(self, i: int) -> tuple[int, set[str]]:
        """Read only attributes attached to this function or closure."""
        t = self.t
        while i and t[i - 1] in ("move", "async", "unsafe", "const", "extern", "pub"):
            i -= 1
        if i and t[i - 1] == ")" and i - 1 in self.pair and t[self.pair[i - 1] - 1] == "pub":
            i = self.pair[i - 1] - 1
        attrs = set()
        while i and t[i - 1] == "]" and i - 1 in self.pair:
            start = self.pair[i - 1]
            if not start or t[start - 1] != "#":
                break
            attrs.add("".join(t[start + 1:i - 1]))
            i = start - 1
        return i, attrs

    def functions(self) -> None:
        t = self.t
        impls = {}
        bodies = {}
        i = 0
        while i + 1 < len(t):
            if t[i] not in ("impl", "fn") or (t[i] == "fn" and not t[i + 1].isidentifier()):
                i += 1
                continue
            start = self.until(i + 1, len(t), {"{", ";", "}", ")"}, header=True)
            if start not in self.pair or t[start] != "{":
                i = start + 1
                continue
            header = " ".join(t[i:start])
            if t[i] == "impl":
                impls[start] = header
            else:
                bodies[i] = (start, header, impls.get(self.parent[i], ""))
                if _VECTOR_TYPE.search(header.partition(" -> ")[2]):
                    self.vector_functions.add(t[i + 1])
            i = start + 1

        for i, (start, header, impl) in bodies.items():
            name = t[i + 1]
            _, attrs = self.attributes(i)
            dispatch = re.search(r"\b(SimdDispatch|Simd64Kernel) for\b", impl)
            if dispatch and name == "call" and "inline(always)" not in attrs:
                self.report(i, "SIMD001", f"{dispatch[1]}::call requires #[inline(always)]")
            # The foundation BVH also has an unrelated scalar visit_wide.
            traversal = name in _TRAVERSALS and not (
                name == "visit_wide" and self.path == "crates/baryx-foundation/src/bvh/slab.rs"
            )
            if traversal and "inline(always)" not in attrs:
                self.report(i, "SIMD004", f"{name} requires #[inline(always)]")
            target = any(a.startswith("target_feature(") for a in attrs)
            if not (dispatch or target) and re.search(r"\bSimd4(?:Dispatch|Ext)?\b", impl + " " + header):
                continue
            if dispatch or target or traversal or _WIDE_BOUND.search(impl + " " + header):
                end = self.pair[start]
                if "|" in t[start:end]:
                    self.closures(start, end, header, impl, bodies)

    def unwrap_prefix(self, i: int) -> tuple[int, set[str]]:
        """Collect attributes on both the borrow and its operand."""
        attrs = set()
        while True:
            i, found = self.attributes(i)
            attrs.update(found)
            if not i or self.t[i - 1] not in ("&", "mut"):
                return i, attrs
            i -= 1

    def callee(self, opening: int) -> int:
        t = self.t
        i = opening - 1
        if t[i] == ">":
            depth = 1
            while depth and i > 0:
                i -= 1
                depth += (t[i] == ">") - (t[i] == "<")
            i -= 2  # name :: < ... >
        return i

    def caller(self, before: int) -> int:
        """Walk outward through borrowed and parenthesized arguments."""
        t = self.t
        while True:
            before, _ = self.unwrap_prefix(before)
            opening = self.parent[before]
            if opening < 1 or t[opening] != "(" or t[before - 1] not in ("(", ","):
                return -1
            call = self.callee(opening)
            if call >= 0 and t[call].isidentifier() and t[call] != "mut":
                return call
            before = opening

    def receiver_start(self, end: int) -> int:
        """Consume a postfix chain backwards, jumping over balanced arguments."""
        t = self.t
        i = end - 1
        while i > 0:
            if t[i] in (")", "]") and i in self.pair:
                i = self.pair[i]
                name = self.callee(i)
                if name >= 0 and t[name].isidentifier():
                    i = name
            if t[i - 1] != ".":
                break
            i -= 2
        return max(i, 0)

    def produces_vector(self, start: int, end: int, wide: set[str], backends: set[str]) -> bool:
        t = self.t
        i = end - 1
        while i >= start:
            if t[i] == ")" and i in self.pair:
                opening = self.pair[i]
                call = self.callee(opening)
                if call >= start and t[call] in _SCALAR_RESULT:
                    # Discard only this conversion, including its receiver and arguments.
                    i = self.receiver_start(i + 1) - 1
                    continue
                if call >= start and (t[call] in self.vector_functions or (
                        t[call] == "read" and t[opening + 1] in backends)):
                    return True
            if ((t[i] in wide and t[i - 1] not in (".", "::"))
                    or (t[i] in backends and t[i + 1] == ".")
                    or (t[i] in ("X", "V", "M") and t[i + 1] in ("::", "("))):
                return True
            i -= 1
        return bool(_VECTOR_TYPE.search(" ".join(t[start:end])))

    def vector_receiver(self, call: int, wide: set[str], backends: set[str]) -> bool:
        end = call - 1
        return self.t[end] == "." and self.produces_vector(self.receiver_start(end), end, wide, backends)

    def carries(self, start: int, end: int, wide: set[str]) -> bool:
        t = self.t
        for i in range(start, end):
            if t[i] in wide and t[i - 1] not in (".", "::"):
                return True
            if t[i] == "lanes" and t[i + 1:i + 3] == ["::", "<"]:
                return True
        return bool(_VECTOR_TYPE.search(" ".join(t[start:end])))

    def elements(self, start: int, end: int) -> list[tuple[int, int]]:
        if self.t[start] not in ("(", "[") or self.pair.get(start) != end - 1:
            return []
        parts = []
        i = start + 1
        while i < end - 1:
            stop = self.until(i, end - 1, {","})
            parts.append((i, stop))
            i = stop + 1
        return parts

    def binding(self, i: int, end: int, wide: set[str], backends: set[str], callbacks: dict[str, bool]) -> None:
        """Classify every initializer before introducing any shadowing bindings."""
        t = self.t
        eq = self.until(i + 1, end, {"=", ";", "}"}, header=True)
        if eq >= end or t[eq] != "=":
            return
        stop = self.until(eq + 1, end, {";", "}"})
        colon = self.until(i + 1, eq, {":"})
        pending = []

        def classify(lo, hi, first, last):
            lhs, rhs = self.elements(lo, hi), self.elements(first, last)
            if lhs and len(lhs) == len(rhs):
                for pattern, value in zip(lhs, rhs):
                    classify(*pattern, *value)
                return
            names = {n for n in t[lo:hi] if n.isidentifier() and n not in ("mut", "ref", "_", "Some", "Ok")}
            while first < last:
                if t[first:first + 2] == ["#", "["]:
                    first = self.pair[first + 1] + 1
                elif t[first] in ("&", "mut", "move"):
                    first += 1
                elif t[first] == "(" and self.pair.get(first) == last - 1:
                    first, last = first + 1, last - 1
                else:
                    break
            closure = first < last and t[first] == "|"
            backend = first + 1 == last and t[first] in backends
            if closure:
                close = self.until(first + 1, last, {"|"}, header=True)
                params = set(t[first + 1:close])
                vector = self.carries(first + 1, last, (wide | backends) - params)
            else:
                vector = self.produces_vector(first, last, wide, backends)
            if lo == i + 1 and _VECTOR_TYPE.search(" ".join(t[colon:eq])):
                vector = True
            inline = "inline(always)" in self.unwrap_prefix(first)[1] if closure else None
            pending.append((names, vector, backend, inline))

        classify(i + 1, colon, eq + 1, stop)
        for names, vector, backend, inline in pending:
            wide.difference_update(names)
            backends.difference_update(names)
            if vector:
                wide.update(names)
            if backend:
                backends.update(names)
            for name in names:
                callbacks.pop(name, None)
                if inline is not None:
                    callbacks[name] = inline

    def check_closure(self, i: int, end: int, wide: set[str], backends: set[str]) -> int:
        """Return the closing pipe so the scan continues inside the closure."""
        t = self.t
        before, attrs = self.unwrap_prefix(i)
        if t[before - 1] not in ("=", "(", "[", "{", ",", ";", "=>", "return", ":"):
            return i  # bitwise or logical OR
        close = self.until(i + 1, end, {"|", ";", "}"}, header=True)
        if close >= end or t[close] != "|":
            return i
        body = close + 1
        if t[body] == "{":
            stop = self.pair[body] + 1
        else:
            stop = self.until(body, end, {",", ";", ")", "]", "}"})
        call = self.caller(before)
        callee = t[call] if call >= 0 else ""
        inline = "inline(always)" in attrs
        params = set(t[i + 1:close])
        vector = self.carries(i + 1, stop, (wide | backends) - params)
        if callee in _TRAVERSALS:
            if not inline:
                self.report(i, "SIMD004", f"{callee} callback requires #[inline(always)]")
        elif callee in _ADAPTERS and (vector or self.vector_receiver(call, wide, backends)):
            self.report(i, "SIMD003", f"{callee} may outline SIMD operations even with #[inline(always)]")
        elif vector and not inline:
            self.report(i, "SIMD002", "SIMD closure may escape dispatch. Use an #[inline(always)] helper")
        return close

    def closures(self, start: int, end: int, header: str, impl: str, bodies: dict) -> None:
        t = self.t
        wide = set()
        if _VECTOR_TYPE.search(impl.partition(" where ")[0]):
            wide.add("self")
        # Look at each bound list independently, including qualified traits
        # before the SIMD bound and bounds in a trailing where clause.
        types = {name for name, bounds in re.findall(r"(\w+) : ([^,()]+)", impl + " " + header)
                 if _WIDE_BOUND.search(" : " + bounds)}
        backends = {"s", "simd"}
        for name, ty in re.findall(r"(\w+) : ([^,()]+)", header):
            if _VECTOR_TYPE.search(ty):
                wide.add(name)
            elif ty.strip() in types:
                backends.add(name)
        # Track shadowing across blocks. Nested functions have independent
        # bounds and cannot capture locals. Nested closures can and must be checked.
        blocks = []
        callbacks = {}
        i = start + 1
        while i < end:
            tok = t[i]
            if i in bodies:
                i = self.pair[bodies[i][0]] + 1
                continue
            if tok == "{":
                blocks.append((wide.copy(), backends.copy(), callbacks.copy()))
            elif tok == "}":
                wide, backends, callbacks = blocks.pop()
            elif tok == "let":
                self.binding(i, end, wide, backends, callbacks)
            elif tok in callbacks and t[i + 1] in (")", ","):
                call = self.caller(i)
                if call >= 0 and t[call] in _TRAVERSALS and not callbacks[tok]:
                    self.report(i, "SIMD004", f"{t[call]} callback {tok} requires #[inline(always)]")
                elif call >= 0 and t[call] in _ADAPTERS and (
                        tok in wide or self.vector_receiver(call, wide, backends)):
                    self.report(i, "SIMD003", f"{t[call]} receives SIMD closure {tok}")
            elif tok == "|":
                i = self.check_closure(i, end, wide, backends)
            i += 1


def check_simd_closures(code: str, path: str, errors: list[str]) -> None:
    """Check sanitized production source using only Python 3.9+ builtins."""
    if (("Simd" in code and _WIDE_SCOPE.search(code)) or "target_feature" in code
            or any(name in code for name in _TRAVERSALS)):
        _SimdScan(code, path, errors).functions()


def _is_trait_impl_header(header: str) -> bool:
    """Return True if an `impl ...` header (before `{`) is a trait impl (`impl ... for Type`).

    Ignores `for<'a>` HRTBs inside `where` clauses or generic bounds.
    """
    # Strip any `where ...` clause first.
    where_m = re.search(r"\bwhere\b", header)
    head = header[: where_m.start()] if where_m else header
    # Remove balanced `<...>` and `(...)` segments so `for<'a>` inside bounds cannot match.
    cleaned: list[str] = []
    angle = 0
    paren = 0
    i = 0
    while i < len(head):
        c = head[i]
        if c == "<":
            angle += 1
        elif c == ">" and angle > 0:
            angle -= 1
        elif c == "(":
            paren += 1
        elif c == ")" and paren > 0:
            paren -= 1
        elif angle == 0 and paren == 0:
            cleaned.append(c)
        i += 1
    return bool(re.search(r"\bfor\b", "".join(cleaned)))


def _count_fn_params(params: str) -> int:
    """Count top-level parameters in a Rust `fn` parameter list (excluding `self`)."""
    s = params.strip()
    if not s:
        return 0
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    for c in s.replace("->", "  "):
        if c in "([{<":
            depth += 1
            cur.append(c)
        elif c in ")]}>":
            depth = max(0, depth - 1)
            cur.append(c)
        elif c == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(c)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    count = 0
    for p in parts:
        # Exclude receiver (`self`, `&self`, `&mut self`, `mut self`, `self: Box<Self>`, etc.)
        if re.match(r"^(?:&\s*(?:'[a-zA-Z0-9_]+\s+)?(?:mut\s+)?|mut\s+)?self(?:\s*:.*)?$", p):
            continue
        count += 1
    return count


# Parameter count (excluding self), receiver and return wrappers.
Signature = tuple[int, str, str]


def _signature(params: str, tail: str) -> Signature:
    receiver = re.match(r"\s*(&\s*(?:'\w+\s+)?)?(mut\s+)?self\b", params)
    kind = "associated"
    if receiver:
        kind = "self"
        if receiver[1]:
            kind = "&mut self" if receiver[2] else "&self"
    # Treat the engines' Res<T> and Res (= Res<()>) aliases as Result.
    wrapper = re.match(r"\s*->\s*(?:::)?(?:\w+::)*(Result|Res|Option)\b", tail)
    result = "plain"
    if wrapper:
        result = "Option" if wrapper[1] == "Option" else "Result"
        if result == "Result" and re.match(r"\s*<\s*(?:\w+::)*Option\b", tail[wrapper.end():]):
            result = "Result<Option>"
    return _count_fn_params(params), kind, result


def _extract_pub_fns_from_body(body: str) -> dict[str, set[Signature]]:
    """Extract top-level `pub ... fn <name>(...) -> signature` inside an impl/macro body."""
    fns: dict[str, set[Signature]] = {}
    fn_re = re.compile(
        r"\bpub(?!\s*\()\s+(?:(?:const|async|unsafe)\s+)*(?:extern\s+)?fn\s+([a-zA-Z0-9_]+)\b"
    )
    bdepth = 0
    j = 0
    n = len(body)
    while j < n:
        c = body[j]
        if c == "{":
            bdepth += 1
            j += 1
        elif c == "}":
            bdepth = max(0, bdepth - 1)
            j += 1
        elif bdepth == 0:
            if c == "#" and j + 1 < n and body[j + 1] == "[":
                j = _find_matching(body, j + 1, "[", "]") + 1
                continue
            fm = fn_re.match(body, j)
            if fm:
                name = fm.group(1)
                k = fm.end()
                while k < n and body[k].isspace():
                    k += 1
                if k < n and body[k] == "<":
                    k = _find_matching(body, k, "<", ">") + 1
                while k < n and body[k].isspace():
                    k += 1
                if k < n and body[k] == "(":
                    close_p = _find_matching(body, k, "(", ")")
                    signature = _signature(body[k + 1 : close_p], body[close_p + 1 :])
                    fns.setdefault(name, set()).add(signature)
                    j = close_p + 1
                    continue
                j = fm.end()
            else:
                j += 1
        else:
            j += 1
    return fns


def extract_impl_pub_fns(
    paths: list[pathlib.Path],
    type_patterns: list[str],
    extra_macro_sources: list[tuple[pathlib.Path, str]] | None = None,
) -> dict[str, set[Signature]]:
    """Extract inherent `pub ... fn` names and signatures from impl blocks matching `type_patterns`."""
    fns: dict[str, set[Signature]] = {}
    compiled = [re.compile(pat) for pat in type_patterns]
    impl_kw_re = re.compile(r"\bimpl\b")

    for path in paths:
        if not path.is_file():
            continue
        code = _strip_cfg_test_items(sanitize_rust(path.read_text(encoding="utf-8")))
        n = len(code)
        idx = 0
        while idx < n:
            m = impl_kw_re.search(code, idx)
            if not m:
                break
            kw_pos = m.start()
            # Verify `impl` is an item-level block, not `impl Trait` in a type position
            # (e.g. `fn f(x: impl Trait)` or `-> impl Trait` or `Option<impl Trait>`).
            p = kw_pos - 1
            while p >= 0 and code[p].isspace():
                p -= 1
            if p >= 0:
                prev_ch = code[p]
                if prev_ch not in ";{}]":
                    # Allow `unsafe impl ...`
                    if not (p >= 5 and code[p - 5 : p + 1] == "unsafe" and (p == 5 or not (code[p - 6].isalnum() or code[p - 6] == "_"))):
                        idx = m.end()
                        continue
            # Find the `{` opening this impl block (ignoring `;` or mismatched delimiters).
            k = m.end()
            angle = 0
            paren = 0
            brace_pos = -1
            while k < n:
                ch = code[k]
                if ch == "<":
                    angle += 1
                elif ch == ">" and angle > 0:
                    angle -= 1
                elif ch == "(":
                    paren += 1
                elif ch == ")" and paren > 0:
                    paren -= 1
                elif ch == ";" and angle == 0 and paren == 0:
                    break
                elif ch == "{" and angle == 0 and paren == 0:
                    brace_pos = k
                    break
                k += 1
            if brace_pos < 0:
                idx = k + 1
                continue
            header = code[kw_pos:brace_pos]
            close_brace = _find_matching(code, brace_pos, "{", "}")
            body = code[brace_pos + 1 : close_brace]
            idx = close_brace + 1
            if _is_trait_impl_header(header):
                continue
            if not any(pat.search(header) for pat in compiled):
                continue
            for name, signatures in _extract_pub_fns_from_body(body).items():
                fns.setdefault(name, set()).update(signatures)

    # Optionally scan named macro_rules! bodies (e.g. `controller_accessors!` in api.rs)
    # when both dimensions invoke the macro inside their `impl` blocks.
    if extra_macro_sources:
        for macro_path, macro_name in extra_macro_sources:
            if not macro_path.is_file():
                continue
            code = _strip_cfg_test_items(sanitize_rust(macro_path.read_text(encoding="utf-8")))
            mm = re.search(rf"\bmacro_rules!\s+{re.escape(macro_name)}\s*\{{", code)
            if not mm:
                continue
            m_open = mm.end() - 1
            m_close = _find_matching(code, m_open, "{", "}")
            m_body = code[m_open + 1 : m_close]
            # Find `=> { ... }` arm bodies inside the macro definition.
            arm_idx = 0
            while arm_idx < len(m_body):
                am = re.search(r"=>\s*\{", m_body[arm_idx:])
                if not am:
                    break
                a_open = arm_idx + am.end() - 1
                a_close = _find_matching(m_body, a_open, "{", "}")
                for name, signatures in _extract_pub_fns_from_body(m_body[a_open + 1 : a_close]).items():
                    fns.setdefault(name, set()).update(signatures)
                arm_idx = a_close + 1
    return fns


def check_2d_3d_symmetry(errors: list[str]) -> None:
    allowlist_path = ROOT / "ci" / "symmetry_allowlist.toml"
    if not allowlist_path.is_file():
        errors.append("[SYMMETRY] missing ci/symmetry_allowlist.toml")
        return
    allow = parse_toml(allowlist_path)

    # Verify both 2D and 3D CharacterVirtual controllers invoke `controller_accessors!`.
    for rel_ctrl in (
        "crates/baryx-character/src/d2/controller.rs",
        "crates/baryx-character/src/d3/controller.rs",
    ):
        ctrl_text = sanitize_rust((ROOT / rel_ctrl).read_text(encoding="utf-8"))
        if "controller_accessors!" not in ctrl_text:
            errors.append(f"[SYMMETRY] {rel_ctrl} no longer invokes `controller_accessors!`")

    char_api_macros = [(ROOT / "crates" / "baryx-character" / "src" / "api.rs", "controller_accessors")]

    def methods(family: str, dim: int) -> dict[str, set[Signature]]:
        crates = ROOT / "crates"
        src = ROOT / "src"
        character = crates / "baryx-character" / "src"
        recording = src / "recording" / f"d{dim}"
        suffix = f"{dim}d"
        if family == "world":
            paths = list((crates / f"baryx-{suffix}" / "src").rglob("*.rs"))
            return extract_impl_pub_fns(paths, [rf"\bWorld{suffix}(?:Core|F64)?\b", r"\$world\b"])
        if family == "live_inspector_frame":
            paths = list((src / "live_inspector").rglob("*.rs"))
            frame = extract_impl_pub_fns(paths, [r"\bLiveInspectorFrame\b"])
            # Shared wire methods have no dimension. Compare paired capture helpers.
            return {name.replace(f"_{suffix}", ""): sig for name, sig in frame.items()
                    if f"_{suffix}" in name}
        if family == "character_virtual":
            paths = list((character / f"d{dim}").rglob("*.rs")) + [character / "lib.rs", character / "debug.rs"]
            return extract_impl_pub_fns(paths, [rf"\bCharacterVirtual{suffix}\b", r"\$controller\b"], char_api_macros)
        root, target = {
            "geom_static_scene": (crates / f"baryx-geom{suffix}" / "src", f"StaticScene{suffix}"),
            "character_snapshot": (character / f"d{dim}", f"CharacterSnapshot{suffix}"),
            "character_peer_batch": (character / f"d{dim}", f"CharacterPeerBatch{suffix}"),
            "delta_encoder": (src / "delta.rs", f"DeltaEncoder{suffix}Core"),
            "delta_decoder": (src / "delta.rs", f"DeltaDecoder{suffix}Core"),
            "world_recorder": (recording, f"WorldRecorder{suffix}Core"),
            "streaming_world_recorder": (recording, f"StreamingWorldRecorder{suffix}Core"),
            "world_replayer": (recording, f"WorldReplayer{suffix}Core"),
        }[family]
        paths = [root] if root.is_file() else list(root.rglob("*.rs"))
        return extract_impl_pub_fns(paths, [rf"\b{target}\b"])

    for family in (
        "world", "character_virtual", "character_snapshot", "character_peer_batch",
        "geom_static_scene", "delta_encoder", "delta_decoder", "world_recorder",
        "streaming_world_recorder", "world_replayer", "live_inspector_frame",
    ):
        key_a, key_b = "only_2d", "only_3d"
        cfg = allow.get(family)
        if not isinstance(cfg, dict):
            errors.append(f"[SYMMETRY] missing `[{family}]` section in ci/symmetry_allowlist.toml")
            continue
        map_a = methods(family, 2)
        map_b = methods(family, 3)
        fns_a = set(map_a)
        fns_b = set(map_b)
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

        # Exceptions pin the exact argument counts. Receiver and return checks always apply.
        exceptions = (allow.get("world_signature_exceptions", {}) if family == "world"
                      else cfg.get("arity_exceptions", {}))
        used = set()
        for name in sorted(fns_a & fns_b):
            if map_a[name] == map_b[name]:
                continue
            if name in exceptions:
                a, b = exceptions[name]
                if ({arity for arity, *_ in map_a[name]} == {a}
                        and {(b, *rest) for _, *rest in map_a[name]} == map_b[name]):
                    used.add(name)
                    continue
            errors.append(
                f"[SYMMETRY] {family}.{name} signature mismatch (arity, receiver, return): "
                f"2D={sorted(map_a[name])} vs 3D={sorted(map_b[name])}"
            )
        if unused := sorted(set(exceptions) - used):
            errors.append(f"[SYMMETRY] {family} stale arity exceptions: {unused}")


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    check_production_file_sizes(errors)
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

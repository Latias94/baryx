#!/usr/bin/env python3
"""Plan, publish and verify the Baryx workspace or standalone verim on crates.io (Python 3.9+)."""

import argparse
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unittest
from dataclasses import dataclass, field
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

_NUM = r"(?:0|[1-9][0-9]*)"
_PRE = rf"(?:{_NUM}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_BODY = rf"{_NUM}\.{_NUM}\.{_NUM}(?:-{_PRE}(?:\.{_PRE})*)?"
TAG_RE = re.compile(rf"^(?P<prefix>verim-)?v(?P<version>{_SEMVER_BODY})$")
SEMVER_RE = re.compile(
    rf"^(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})(?:-(?P<pre>{_PRE}(?:\.{_PRE})*))?(?:\+[0-9A-Za-z.-]+)?$"
)
COMP_RE = re.compile(
    r"^(?P<op>\^|~|>=|<=|=|>|<)?\s*(?P<major>0|[1-9][0-9]*)(?:\.(?P<minor>\*|x|X|0|[1-9][0-9]*)(?:\.(?P<patch>\*|x|X|0|[1-9][0-9]*))?)?(?:-(?P<pre>[0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)


@dataclass(frozen=True)
class ReleasePlan:
    scope: str
    version: str
    order: list
    package_dir: Path
    external_reqs: dict = field(default_factory=dict)
    verim_version: str = None


def parse_tag(tag):
    match = TAG_RE.fullmatch(tag)
    if not match:
        raise ValueError(
            f"Invalid release tag {tag!r}; expected vX.Y.Z or verim-vX.Y.Z (with optional SemVer prerelease)"
        )
    scope = "verim" if match.group("prefix") else "baryx"
    return scope, match.group("version")


def resolve_target(scope, tag, expected_version):
    if tag is not None:
        tag_scope, tag_version = parse_tag(tag)
        if scope is not None and scope != tag_scope:
            raise ValueError(f"--scope {scope} conflicts with --tag {tag} (implies {tag_scope})")
        if expected_version is not None and expected_version != tag_version:
            raise ValueError(
                f"--expected-version {expected_version} conflicts with --tag {tag} (implies {tag_version})"
            )
        return tag_scope, tag_version
    return scope or "all", expected_version


def parse_semver(version_str):
    match = SEMVER_RE.fullmatch(version_str.strip())
    if not match:
        raise ValueError(f"Invalid SemVer version: {version_str!r}")
    pre_raw = match.group("pre")
    pre = () if pre_raw is None else tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in pre_raw.split(".")
    )
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        pre,
    )


def compare_semver(a, b):
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    pre_a, pre_b = a[3], b[3]
    if not pre_a and not pre_b:
        return 0
    if not pre_a:
        return 1
    if not pre_b:
        return -1
    if pre_a == pre_b:
        return 0
    return -1 if pre_a < pre_b else 1


def _parse_comparator(clause):
    clause = clause.strip()
    if clause in ("*", "x", "X"):
        return None
    match = COMP_RE.fullmatch(clause)
    if not match:
        raise ValueError(f"Unsupported SemVer requirement comparator: {clause!r}")
    op = match.group("op")
    major = int(match.group("major"))
    minor_raw = match.group("minor")
    patch_raw = match.group("patch")
    pre_raw = match.group("pre")

    is_wild_minor = minor_raw in ("*", "x", "X")
    is_wild_patch = patch_raw in ("*", "x", "X")
    if is_wild_minor or is_wild_patch:
        if op not in (None, "=") or pre_raw is not None:
            raise ValueError(f"Unsupported wildcard SemVer comparator: {clause!r}")
        if is_wild_minor:
            if patch_raw is not None and not is_wild_patch:
                raise ValueError(f"Unsupported wildcard SemVer comparator: {clause!r}")
            return "=", major, None, None, ()
        return "=", major, int(minor_raw), None, ()

    op = op or "^"
    minor = int(minor_raw) if minor_raw is not None else None
    patch = int(patch_raw) if patch_raw is not None else None
    if pre_raw is not None and (minor is None or patch is None):
        raise ValueError(f"Unsupported partial prerelease comparator: {clause!r}")
    pre = () if pre_raw is None else tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in pre_raw.split(".")
    )
    return op, major, minor, patch, pre


def _comparator_matches(ver, comp):
    """Match Rust `semver::Comparator` semantics exactly, including partial/wildcard & prerelease bounds."""
    if comp is None:
        return True
    op, major, minor, patch, pre = comp
    lo = (major, minor or 0, patch or 0, pre)

    if op == "=":
        if ver[0] != major:
            return False
        if minor is not None and ver[1] != minor:
            return False
        if patch is not None:
            return ver[2] == patch and ver[3] == pre
        return True
    if op == ">":
        if ver[0] != major:
            return ver[0] > major
        if minor is None:
            return False
        if ver[1] != minor:
            return ver[1] > minor
        if patch is None:
            return False
        return compare_semver(ver, lo) > 0
    if op == ">=":
        return compare_semver(ver, lo) >= 0
    if op == "<":
        if ver[0] != major:
            return ver[0] < major
        if minor is None:
            return False
        if ver[1] != minor:
            return ver[1] < minor
        if patch is None:
            return False
        return compare_semver(ver, lo) < 0
    if op == "<=":
        if ver[0] != major:
            return ver[0] < major
        if minor is None:
            return True
        if ver[1] != minor:
            return ver[1] < minor
        if patch is None:
            return True
        return compare_semver(ver, lo) <= 0
    if op == "~":
        if compare_semver(ver, lo) < 0:
            return False
        if ver[0] != major:
            return False
        if minor is not None and ver[1] != minor:
            return False
        return True
    if op == "^":
        if compare_semver(ver, lo) < 0:
            return False
        if ver[0] != major:
            return False
        if minor is None:
            return True
        if major > 0:
            return True
        if ver[1] != minor:
            return False
        if patch is None or minor > 0:
            return True
        return ver[2] == patch
    raise ValueError(f"Unknown comparator operator: {op!r}")


def semver_matches(version_str, req_str):
    """Evaluate whether a concrete SemVer version satisfies a Cargo SemVer requirement."""
    ver = parse_semver(version_str)
    clauses = [_parse_comparator(part) for part in req_str.split(",") if part.strip()]
    if not clauses:
        raise ValueError(f"Empty SemVer requirement: {req_str!r}")
    if ver[3]:
        # Per Cargo SemVer rules, prerelease versions only match if a comparator names a prerelease
        # on the same (major, minor, patch) triple.
        allows_pre = any(
            comp is not None
            and comp[4]
            and (comp[1], comp[2] or 0, comp[3] or 0) == ver[:3]
            for comp in clauses
        )
        if not allows_pre:
            return False
    return all(_comparator_matches(ver, comp) for comp in clauses)


def changelog_path(scope):
    if scope == "verim":
        return ROOT / "crates" / "verim" / "CHANGELOG.md"
    return ROOT / "CHANGELOG.md"


def _toposort(pending):
    order = []
    pending = {name: set(deps) for name, deps in pending.items()}
    while pending:
        ready = min((name for name, deps in pending.items() if not deps), default=None)
        if ready is None:
            raise ValueError(f"Dependency cycle blocks {sorted(pending)}")
        order.append(ready)
        del pending[ready]
        for deps in pending.values():
            deps.discard(ready)
    return order


def plan_from_metadata(metadata, expected_version=None, scope="all"):
    packages = {
        p["name"]: p for p in metadata["packages"]
        if p["id"] in metadata["workspace_members"]
        and (p["publish"] is None or "crates-io" in p["publish"])
    }
    package_dir = Path(metadata["target_directory"]) / "package"

    if scope == "verim":
        if "verim" not in packages:
            raise ValueError("Publishable crate `verim` not found in workspace metadata")
        verim_pkg = packages["verim"]
        version = verim_pkg["version"]
        if expected_version is not None and version != expected_version:
            raise ValueError(f"Expected verim {expected_version}, found {version}")
        for dep in verim_pkg["dependencies"]:
            if dep.get("path") and dep["kind"] != "dev":
                raise ValueError(f"verim must not depend on internal path crate {dep['name']}")
        return ReleasePlan(
            scope="verim",
            version=version,
            order=["verim"],
            package_dir=package_dir,
            external_reqs={},
            verim_version=version,
        )

    verim_pkg = packages.get("verim")
    verim_version = verim_pkg["version"] if verim_pkg is not None else None
    baryx_packages = {name: pkg for name, pkg in packages.items() if name != "verim"}
    if not baryx_packages:
        raise ValueError("No publishable Baryx workspace crates found")

    baryx_versions = {p["version"] for p in baryx_packages.values()}
    if len(baryx_versions) != 1:
        raise ValueError(f"Expected one publishable Baryx workspace version, found {sorted(baryx_versions)}")
    version = baryx_versions.pop()

    if expected_version is not None and version != expected_version:
        hint = ""
        if verim_version == expected_version:
            hint = f" (verim is {verim_version}; pass --scope verim or --tag verim-v{expected_version})"
        raise ValueError(f"Expected {expected_version}, found {version}{hint}")

    include_verim = verim_pkg is not None and verim_version == version
    selected = packages if include_verim else baryx_packages

    # Include optional and build dependencies even if default features omit them.
    pending = {}
    external_reqs = {}
    for name, package in selected.items():
        pending[name] = set()
        for dep in package["dependencies"]:
            if not dep.get("path") or dep["kind"] == "dev":
                continue
            if dep["req"] == "*":
                raise ValueError(f"{name} needs a versioned, publishable {dep['name']}")
            if dep["name"] in selected:
                pending[name].add(dep["name"])
            elif dep["name"] == "verim" and verim_pkg is not None:
                if not semver_matches(verim_version, dep["req"]):
                    raise ValueError(
                        f"{name} requires verim {dep['req']}, not satisfied by workspace verim {verim_version}"
                    )
                external_reqs.setdefault("verim", set()).add(dep["req"])
            else:
                raise ValueError(f"{name} needs a versioned, publishable {dep['name']}")

    order = _toposort(pending)
    return ReleasePlan(
        scope=scope,
        version=version,
        order=order,
        package_dir=package_dir,
        external_reqs={k: sorted(v) for k, v in external_reqs.items()},
        verim_version=verim_version,
    )


def release_plan(expected_version, scope="all"):
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        cwd=ROOT, capture_output=True, check=True,
        env={k: v for k, v in os.environ.items() if k != "CARGO_REGISTRY_TOKEN"},
    )
    metadata = json.loads(result.stdout)
    return plan_from_metadata(metadata, expected_version=expected_version, scope=scope)


def release_checksums(args, plan):
    """Pin every expected digest before polling the index or uploading anything."""
    archives = {name: f"{name}-{plan.version}.crate" for name in plan.order}
    if args.checksums:
        entries = {}
        for line in args.checksums.read_text(encoding="utf-8").splitlines():
            match = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+\.crate)", line)
            if not match:
                raise ValueError(f"Malformed checksum in {args.checksums}")
            filename = Path(match[2]).name
            if filename in entries:
                raise ValueError(f"Duplicate checksum for {filename} in {args.checksums}")
            entries[filename] = match[1].lower()
        missing = set(archives.values()) - entries.keys()
        if missing:
            raise ValueError(f"Missing SHA-256 checksums for {sorted(missing)}")
        return {name: entries[filename] for name, filename in archives.items()}

    # Rebuild selected crates together so unpublished path dependencies resolve and stale
    # archives from an earlier checkout cannot silently authorize a different release.
    command = ["cargo", "package", "--locked", "--no-verify"]
    if plan.scope == "verim":
        command.extend(["-p", "verim"])
    elif not plan.external_reqs:
        command.append("--workspace")
    else:
        for name in plan.order:
            command.extend(["-p", name])
    subprocess.run(
        command,
        cwd=ROOT, check=True, timeout=args.publish_timeout,
        env={k: v for k, v in os.environ.items() if k != "CARGO_REGISTRY_TOKEN"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return {
        name: hashlib.sha256((plan.package_dir / filename).read_bytes()).hexdigest()
        for name, filename in archives.items()
    }


def release_notes(version, scope="all", *, changelog=None):
    path = changelog if changelog is not None else changelog_path(scope)
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"^##[ \t]+", text, flags=re.MULTILINE)[1:]
    matches = []
    for section in sections:
        title, _, body = section.partition("\n")
        if re.fullmatch(rf"\[{re.escape(version)}\](?:\s+-\s+.+)?", title.strip()):
            matches.append(body.strip())
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"Expected exactly one non-empty changelog section for {version} in {path}")
    return matches[0] + "\n"


def index_url(name):
    name = name.lower()
    if len(name) <= 2:
        prefix = str(len(name))
    elif len(name) == 3:
        prefix = f"3/{name[0]}"
    else:
        prefix = f"{name[:2]}/{name[2:4]}"
    return f"https://index.crates.io/{prefix}/{name}"


def visible(name, version, timeout, expected):
    request = Request(index_url(name), headers={"User-Agent": "baryx-release (github.com/Latias94/baryx)"})
    try:
        with urlopen(request, timeout=timeout) as response:
            for line in response:
                record = json.loads(line)
                if record["name"] == name and record["vers"] == version:
                    if record["yanked"]:
                        raise RuntimeError(f"{name} {version} is yanked")
                    if record.get("cksum") != expected:
                        raise RuntimeError(
                            f"{name} {version} SHA-256 checksum mismatch: "
                            f"expected {expected}, crates.io returned a different or missing cksum"
                        )
                    return True
            return False
    except HTTPError as error:
        if error.code == 404:
            return False
        if error.code != 429 and error.code < 500:
            raise RuntimeError(f"Index returned HTTP {error.code} for {name}") from None
        raise


def visible_requirement(name, reqs, timeout):
    """Return the first non-yanked published version of `name` satisfying all SemVer `reqs`, or None."""
    request = Request(index_url(name), headers={"User-Agent": "baryx-release (github.com/Latias94/baryx)"})
    try:
        with urlopen(request, timeout=timeout) as response:
            matched = []
            for line in response:
                record = json.loads(line)
                if record["name"] == name and not record.get("yanked", False):
                    vers = record["vers"]
                    if all(semver_matches(vers, req) for req in reqs):
                        matched.append(vers)
            if not matched:
                return None
            matched.sort(key=functools.cmp_to_key(lambda a, b: compare_semver(parse_semver(a), parse_semver(b))))
            return matched[-1]
    except HTTPError as error:
        if error.code == 404:
            return None
        if error.code != 429 and error.code < 500:
            raise RuntimeError(f"Index returned HTTP {error.code} for {name}") from None
        raise


def check_index(name, version, deadline, interval, *, wait, expected):
    # A transport failure is never evidence that a version is absent.
    while time.monotonic() < deadline:
        try:
            timeout = max(0.1, min(15, deadline - time.monotonic()))
            found = visible(name, version, timeout, expected)
            if found or not wait:
                return found
        except (URLError, OSError, HTTPException):
            print(f"Retrying sparse index for {name}", file=sys.stderr)
        time.sleep(max(0, min(interval, deadline - time.monotonic())))
    raise TimeoutError(f"Timed out checking {name} {version} on crates.io")


def check_external_requirements(external_reqs, deadline, interval):
    """Ensure decoupled internal crates (e.g. verim) satisfy workspace SemVer reqs on crates.io."""
    resolved = {}
    for name, reqs in sorted(external_reqs.items()):
        while time.monotonic() < deadline:
            try:
                timeout = max(0.1, min(15, deadline - time.monotonic()))
                matched = visible_requirement(name, reqs, timeout)
                if matched is None:
                    raise RuntimeError(
                        f"Published crate `{name}` on crates.io does not satisfy workspace requirement(s) "
                        f"{reqs}; publish `{name}` first (e.g. via {name}-vX.Y.Z)"
                    )
                resolved[name] = matched
                break
            except (URLError, OSError, HTTPException):
                print(f"Retrying sparse index for external dependency {name}", file=sys.stderr)
            time.sleep(max(0, min(interval, deadline - time.monotonic())))
        else:
            raise TimeoutError(f"Timed out checking published `{name}` requirements {reqs} on crates.io")
    return resolved


def publish(args, plan, checksums):
    version = plan.version
    order = plan.order
    journal = {
        "sha": os.environ.get("GITHUB_SHA"),
        "scope": plan.scope,
        "version": version,
        "dry_run": args.dry_run,
        "crates": {name: "pending" for name in order},
    }
    if plan.external_reqs:
        resolved = check_external_requirements(
            plan.external_reqs, time.monotonic() + args.index_timeout, args.poll_interval
        )
        journal["external_dependencies"] = resolved
        for dep_name, dep_ver in resolved.items():
            print(f"Verified published dependency {dep_name} {dep_ver} satisfies {plan.external_reqs[dep_name]}", flush=True)

    def record(name, status):
        journal["crates"][name] = status
        print(f"{name} {version}: {status}", flush=True)
        if args.journal:
            args.journal.parent.mkdir(parents=True, exist_ok=True)
            temp = args.journal.with_name(args.journal.name + ".tmp")
            temp.write_text(json.dumps(journal, indent=2) + "\n", encoding="utf-8")
            temp.replace(args.journal)

    def submit(names):
        command = ["cargo", "publish", "--locked"]
        for name in names:
            command.extend(["-p", name])
            record(name, "checking-package" if args.dry_run else "publishing")
        command.extend(["--registry", "crates-io"])
        if args.dry_run:
            command.append("--dry-run")
        if args.no_verify:
            command.append("--no-verify")
        # Never relay registry responses or subprocess output to logs or receipts.
        try:
            subprocess.run(
                command, cwd=ROOT, check=True, timeout=args.publish_timeout,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            for name in names:
                record(name, "dry-run-failed" if args.dry_run else "publish-failed")
            raise

    def indexed(name, wait):
        record(name, "awaiting-index" if wait else "checking")
        try:
            return check_index(
                name, version, time.monotonic() + args.index_timeout,
                args.poll_interval, wait=wait, expected=checksums[name],
            )
        except (RuntimeError, ValueError, OSError):
            record(name, "visibility-failed" if wait else "check-failed")
            raise

    # Dry runs must resolve unpublished siblings together. Real uploads must
    # become visible to Cargo before a dependent can be published separately.
    missing = []
    for name in order:
        if indexed(name, wait=False):
            record(name, "already-published")
        elif args.dry_run:
            missing.append(name)
        else:
            submit([name])
            indexed(name, wait=True)
            record(name, "published")
    if missing:
        submit(missing)
        for name in missing:
            record(name, "dry-run")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--check-external-deps", action="store_true")
    mode.add_argument("--package-only", action="store_true")
    mode.add_argument("--check-changelog", metavar="VERSION")
    mode.add_argument("--extract-notes", metavar="VERSION")
    mode.add_argument("--verify-published", action="store_true")
    mode.add_argument("--yes", action="store_true", help="Publish missing versions to crates.io")
    parser.add_argument(
        "--scope", choices=("all", "baryx", "verim"),
        help="Target release scope (default: all, or auto-derived from --tag)",
    )
    parser.add_argument(
        "--tag",
        help="Release tag (vX.Y.Z for Baryx workspace or verim-vX.Y.Z for standalone verim)",
    )
    parser.add_argument("--expected-version")
    parser.add_argument(
        "--checksums", type=Path,
        help="Use a trusted sha256sum file (SHA256  name-version.crate) instead of packaging",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--index-timeout", type=int, default=300)
    parser.add_argument("--poll-interval", type=float, default=2)
    parser.add_argument("--publish-timeout", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    if args.checksums and not (args.verify_published or args.yes):
        parser.error("--checksums requires --verify-published or --yes")
    if args.output and not args.extract_notes:
        parser.error("--output requires --extract-notes")
    if (args.dry_run or args.no_verify or args.journal) and not args.yes:
        parser.error("--dry-run, --no-verify and --journal require --yes")
    if args.index_timeout <= 0 or args.publish_timeout <= 0 or not args.poll_interval > 0:
        parser.error("timeouts and polling interval must be positive")

    scope, expected_version = resolve_target(args.scope, args.tag, args.expected_version)

    if args.check_changelog is not None or args.extract_notes is not None:
        target_version = args.check_changelog or args.extract_notes or ""
        if expected_version is not None and target_version != expected_version:
            raise ValueError(
                f"Changelog version {target_version} conflicts with expected version {expected_version}"
            )
        notes = release_notes(target_version, scope=scope)
        if args.output:
            args.output.write_text(notes, encoding="utf-8")
        elif args.extract_notes:
            sys.stdout.write(notes)
        return

    plan = release_plan(expected_version, scope=scope)
    if args.plan_only:
        payload = {"version": plan.version, "crates": plan.order}
        if plan.external_reqs:
            payload["external_dependencies"] = plan.external_reqs
        print(json.dumps(payload, indent=2))
        return

    if args.check_external_deps:
        if plan.external_reqs:
            resolved = check_external_requirements(
                plan.external_reqs, time.monotonic() + args.index_timeout, args.poll_interval
            )
            for dep_name, dep_ver in resolved.items():
                print(
                    f"Verified published dependency {dep_name} {dep_ver} satisfies {plan.external_reqs[dep_name]}"
                )
        else:
            print("No external decoupled workspace dependencies to check.")
        return

    if args.package_only:
        if scope == "all" and plan.external_reqs:
            raise ValueError(
                f"Workspace has decoupled verim ({plan.verim_version}) vs Baryx ({plan.version}); "
                "specify --scope baryx, --scope verim, or --tag to package"
            )
        checksums = release_checksums(args, plan)
        for name in plan.order:
            print(f"{checksums[name]}  {name}-{plan.version}.crate")
        return

    if scope == "all" and plan.external_reqs:
        raise ValueError(
            f"Workspace has decoupled verim ({plan.verim_version}) vs Baryx ({plan.version}); "
            "specify --scope baryx, --scope verim, or --tag to publish or verify"
        )

    checksums = release_checksums(args, plan)
    if args.verify_published:
        deadline = time.monotonic() + args.index_timeout
        if plan.external_reqs:
            resolved = check_external_requirements(plan.external_reqs, deadline, args.poll_interval)
            for dep_name, dep_ver in resolved.items():
                print(f"Verified published dependency {dep_name} {dep_ver}")
        for name in plan.order:
            check_index(name, plan.version, deadline, args.poll_interval, wait=True, expected=checksums[name])
            print(f"Verified {name} {plan.version}")
    else:
        publish(args, plan, checksums)


class PublishTests(unittest.TestCase):
    """Offline regression checks. Run with `python -m unittest tools.publish` or `tools/publish.py`."""

    @staticmethod
    def _mock_metadata(verim_version="0.3.0", baryx_version="0.3.0", verim_req="^0.3.0"):
        def pkg(name, version, deps):
            return {
                "id": f"path+file:///repo/{name}#{version}",
                "name": name,
                "version": version,
                "publish": None,
                "dependencies": [
                    {"name": d, "req": r, "kind": None, "path": f"/repo/{d}"}
                    for d, r in deps
                ],
            }

        pkgs = [
            pkg("verim", verim_version, []),
            pkg("baryx-foundation", baryx_version, [("verim", verim_req)]),
            pkg("baryx-core", baryx_version, [("baryx-foundation", f"^{baryx_version}")]),
            pkg(
                "baryx",
                baryx_version,
                [
                    ("baryx-foundation", f"^{baryx_version}"),
                    ("baryx-core", f"^{baryx_version}"),
                ],
            ),
        ]
        return {
            "target_directory": "/repo/target",
            "workspace_members": [p["id"] for p in pkgs],
            "packages": pkgs,
        }

    def test_checksum_mismatch_is_fatal(self):
        from io import BytesIO
        from unittest.mock import patch

        record = {"name": "verim", "vers": "0.1.0", "yanked": False, "cksum": "0" * 64}
        for wait in (False, True):
            response = BytesIO(json.dumps(record).encode())
            with patch(__name__ + ".urlopen", return_value=response) as request:
                with self.assertRaisesRegex(RuntimeError, "SHA-256 checksum mismatch"):
                    check_index("verim", "0.1.0", time.monotonic() + 1, 0, wait=wait, expected="1" * 64)
                request.assert_called_once()

    def test_tag_parsing_and_scope_resolution(self):
        self.assertEqual(resolve_target(None, "v0.3.0", None), ("baryx", "0.3.0"))
        self.assertEqual(resolve_target(None, "v0.4.0-rc.1", None), ("baryx", "0.4.0-rc.1"))
        self.assertEqual(resolve_target(None, "verim-v0.3.0", None), ("verim", "0.3.0"))
        self.assertEqual(resolve_target(None, "verim-v0.3.1-beta.2", None), ("verim", "0.3.1-beta.2"))
        self.assertEqual(resolve_target(None, None, "0.3.0"), ("all", "0.3.0"))
        with self.assertRaises(ValueError):
            resolve_target(None, "bad-v0.3.0", None)
        with self.assertRaises(ValueError):
            resolve_target("verim", "v0.3.0", None)
        with self.assertRaises(ValueError):
            resolve_target("baryx", "verim-v0.3.0", None)
        with self.assertRaises(ValueError):
            resolve_target(None, "verim-v0.3.1", "0.3.0")

    def test_semver_matching(self):
        self.assertTrue(semver_matches("0.3.0", "^0.3.0"))
        self.assertTrue(semver_matches("0.3.5", "^0.3.0"))
        self.assertTrue(semver_matches("0.3.5", "0.3.0"))
        self.assertFalse(semver_matches("0.4.0", "^0.3.0"))
        self.assertFalse(semver_matches("0.2.9", "^0.3.0"))
        self.assertFalse(semver_matches("0.3.1-rc.1", "^0.3.0"))
        self.assertTrue(semver_matches("0.3.1-rc.2", "^0.3.1-rc.1"))
        # Compound prerelease must not cross caret/tilde minor/major boundaries.
        self.assertFalse(semver_matches("0.4.0-rc.1", "^0.3.0, <0.4.0-rc.2"))
        self.assertFalse(semver_matches("0.4.0-rc.1", "~0.3.0, <0.4.0-rc.2"))
        self.assertFalse(semver_matches("2.0.0-rc.1", "^1.2.3, <2.0.0-rc.2"))
        # Partial wildcards supported by Cargo.
        self.assertTrue(semver_matches("0.3.5", "0.3.*"))
        self.assertFalse(semver_matches("0.4.0", "0.3.*"))
        self.assertTrue(semver_matches("1.9.4", "1.*"))
        self.assertFalse(semver_matches("2.0.0", "1.*"))
        self.assertTrue(semver_matches("1.2.7", "1.2.x"))
        self.assertTrue(semver_matches("1.5.2", "^1.2.3"))
        self.assertFalse(semver_matches("2.0.0", "^1.2.3"))
        self.assertTrue(semver_matches("0.3.4", ">=0.3.0, <0.4.0"))
        self.assertTrue(semver_matches("0.3.0", "=0.3.0"))
        self.assertFalse(semver_matches("0.3.1", "=0.3.0"))

    def test_plan_unified_lockstep_and_standalone_verim(self):
        meta = self._mock_metadata(verim_version="0.3.0", baryx_version="0.3.0")
        plan_all = plan_from_metadata(meta, expected_version="0.3.0", scope="all")
        self.assertEqual(plan_all.version, "0.3.0")
        self.assertEqual(plan_all.order, ["verim", "baryx-foundation", "baryx-core", "baryx"])
        self.assertEqual(plan_all.external_reqs, {})

        plan_baryx = plan_from_metadata(meta, expected_version="0.3.0", scope="baryx")
        self.assertEqual(plan_baryx.order, ["verim", "baryx-foundation", "baryx-core", "baryx"])
        self.assertEqual(plan_baryx.external_reqs, {})

        plan_verim = plan_from_metadata(meta, expected_version="0.3.0", scope="verim")
        self.assertEqual(plan_verim.version, "0.3.0")
        self.assertEqual(plan_verim.order, ["verim"])
        self.assertEqual(plan_verim.external_reqs, {})

    def test_plan_decoupled_verim_excludes_verim_from_baryx_and_validates_req(self):
        meta = self._mock_metadata(verim_version="0.3.1", baryx_version="0.4.0", verim_req="^0.3.0")
        plan_verim = plan_from_metadata(meta, expected_version="0.3.1", scope="verim")
        self.assertEqual(plan_verim.order, ["verim"])

        plan_baryx = plan_from_metadata(meta, expected_version="0.4.0", scope="baryx")
        self.assertEqual(plan_baryx.version, "0.4.0")
        self.assertEqual(plan_baryx.order, ["baryx-foundation", "baryx-core", "baryx"])
        self.assertEqual(plan_baryx.external_reqs, {"verim": ["^0.3.0"]})

        # Unsatisfied SemVer requirement must be rejected.
        bad_meta = self._mock_metadata(verim_version="0.4.0", baryx_version="0.4.0", verim_req="^0.3.0")
        bad_meta["packages"][0]["version"] = "0.5.0"
        with self.assertRaisesRegex(ValueError, "not satisfied"):
            plan_from_metadata(bad_meta, expected_version="0.4.0", scope="baryx")

    def test_external_requirement_index_verification(self):
        from io import BytesIO
        from unittest.mock import patch

        records = "\n".join([
            json.dumps({"name": "verim", "vers": "0.2.0", "yanked": False}),
            json.dumps({"name": "verim", "vers": "0.3.0", "yanked": True}),
            json.dumps({"name": "verim", "vers": "0.3.1", "yanked": False}),
        ]).encode()
        with patch(__name__ + ".urlopen", return_value=BytesIO(records)):
            resolved = check_external_requirements({"verim": ["^0.3.0"]}, time.monotonic() + 1, 0)
            self.assertEqual(resolved, {"verim": "0.3.1"})

        yanked_only = json.dumps({"name": "verim", "vers": "0.3.0", "yanked": True}).encode()
        with patch(__name__ + ".urlopen", return_value=BytesIO(yanked_only)):
            with self.assertRaisesRegex(RuntimeError, "does not satisfy"):
                check_external_requirements({"verim": ["^0.3.0"]}, time.monotonic() + 1, 0)

        # Stable release must sort strictly higher than prereleases of the same triple.
        mixed_pre = "\n".join([
            json.dumps({"name": "verim", "vers": "0.4.0", "yanked": False}),
            json.dumps({"name": "verim", "vers": "0.4.0-rc.1", "yanked": False}),
            json.dumps({"name": "verim", "vers": "0.4.0-rc.2", "yanked": False}),
        ]).encode()
        with patch(__name__ + ".urlopen", return_value=BytesIO(mixed_pre)):
            resolved = check_external_requirements({"verim": ["^0.4.0-rc.1"]}, time.monotonic() + 1, 0)
            self.assertEqual(resolved, {"verim": "0.4.0"})

    def test_changelog_extraction_for_baryx_and_verim(self):
        baryx_notes = release_notes("0.3.0", scope="baryx")
        self.assertIn("### Changed", baryx_notes)
        verim_notes = release_notes("0.3.0", scope="verim")
        self.assertIn("SymMat3", verim_notes)
        with self.assertRaises(ValueError):
            release_notes("9.9.9", scope="verim")


if __name__ == "__main__":
    # Redirected release notes must retain Unicode on Windows, too.
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Release failed: {error}")

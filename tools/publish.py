#!/usr/bin/env python3
"""Plan, publish and verify the Baryx workspace on crates.io (Python 3.9+)."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unittest
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def release_plan(expected_version):
    result = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
        cwd=ROOT, capture_output=True, check=True,
        env={k: v for k, v in os.environ.items() if k != "CARGO_REGISTRY_TOKEN"},
    )
    metadata = json.loads(result.stdout)
    packages = {
        p["name"]: p for p in metadata["packages"]
        if p["id"] in metadata["workspace_members"]
        and (p["publish"] is None or "crates-io" in p["publish"])
    }
    versions = {p["version"] for p in packages.values()}
    if len(versions) != 1:
        raise ValueError(f"Expected one publishable workspace version, found {sorted(versions)}")
    version = versions.pop()
    if expected_version is not None and version != expected_version:
        raise ValueError(f"Expected {expected_version}, found {version}")

    # Include optional and build dependencies even if default features omit them.
    pending = {}
    for name, package in packages.items():
        pending[name] = set()
        for dep in package["dependencies"]:
            if not dep.get("path") or dep["kind"] == "dev":
                continue
            if dep["name"] not in packages or dep["req"] == "*":
                raise ValueError(f"{name} needs a versioned, publishable {dep['name']}")
            pending[name].add(dep["name"])

    order = []
    while pending:
        ready = min((name for name, deps in pending.items() if not deps), default=None)
        if ready is None:
            raise ValueError(f"Dependency cycle blocks {sorted(pending)}")
        order.append(ready)
        del pending[ready]
        for deps in pending.values():
            deps.discard(ready)
    return version, order, Path(metadata["target_directory"]) / "package"


def release_checksums(args, version, order, package_dir):
    """Pin every expected digest before polling the index or uploading anything."""
    archives = {name: f"{name}-{version}.crate" for name in order}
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

    # Rebuild together so unpublished path dependencies resolve and stale archives
    # from an earlier checkout cannot silently authorize a different release.
    subprocess.run(
        ["cargo", "package", "--locked", "--workspace", "--no-verify"],
        cwd=ROOT, check=True, timeout=args.publish_timeout,
        env={k: v for k, v in os.environ.items() if k != "CARGO_REGISTRY_TOKEN"},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return {
        name: hashlib.sha256((package_dir / filename).read_bytes()).hexdigest()
        for name, filename in archives.items()
    }


def release_notes(version):
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    sections = re.split(r"^##[ \t]+", text, flags=re.MULTILINE)[1:]
    matches = []
    for section in sections:
        title, _, body = section.partition("\n")
        if re.fullmatch(rf"\[{re.escape(version)}\](?:\s+-\s+.+)?", title.strip()):
            matches.append(body.strip())
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"Expected exactly one non-empty changelog section for {version}")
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


def publish(args, version, order, checksums):
    journal = {
        "sha": os.environ.get("GITHUB_SHA"), "version": version, "dry_run": args.dry_run,
        "crates": {name: "pending" for name in order},
    }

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
    mode.add_argument("--check-changelog", metavar="VERSION")
    mode.add_argument("--extract-notes", metavar="VERSION")
    mode.add_argument("--verify-published", action="store_true")
    mode.add_argument("--yes", action="store_true", help="Publish missing versions to crates.io")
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

    if args.check_changelog is not None or args.extract_notes is not None:
        notes = release_notes(args.check_changelog or args.extract_notes or "")
        if args.output:
            args.output.write_text(notes, encoding="utf-8")
        elif args.extract_notes:
            sys.stdout.write(notes)
        return

    version, order, package_dir = release_plan(args.expected_version)
    if args.plan_only:
        print(json.dumps({"version": version, "crates": order}, indent=2))
        return

    checksums = release_checksums(args, version, order, package_dir)
    if args.verify_published:
        deadline = time.monotonic() + args.index_timeout
        for name in order:
            check_index(name, version, deadline, args.poll_interval, wait=True, expected=checksums[name])
            print(f"Verified {name} {version}")
    else:
        publish(args, version, order, checksums)


class IndexTests(unittest.TestCase):
    """Offline regression check. Run with python -m unittest tools.publish."""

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


if __name__ == "__main__":
    # Redirected release notes must retain Unicode on Windows, too.
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Release failed: {error}")

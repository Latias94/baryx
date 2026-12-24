"""Render cross-engine physics benchmark JSON as a seven-engine Markdown comparison."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


ENGINES = {
    "baryx": ("Baryx", (2, 3)),
    "rapier3d": ("Rapier3D", (3,)),
    "physx": ("PhysX", (3,)),
    "jolt": ("Jolt", (3,)),
    "box3d": ("Box3D", (3,)),
    "rapier2d": ("Rapier2D", (2,)),
    "box2d": ("Box2D", (2,)),
}
STATUS = {
    "passed": "PASS",
    "missing": "MISSING",
    "partial": "PARTIAL",
    "failed_setup": "FAIL_SETUP",
    "failed_quality": "FAIL_QUALITY",
}


def load(paths):
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            data = data.get("results", [data])
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain physics rows")
        for row in data:
            if not isinstance(row, dict) or "scenario" not in row:
                raise ValueError(f"{path} contains a non-physics row")
            yield row


def escape(value):
    return str(value).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")


def aggregate(rows):
    groups = {}
    failures = []
    for row in rows:
        dim, engine, name = row["dimension"], row["engine"].lower(), row["scenario"]
        status = row["status"]
        if engine not in ENGINES or dim not in ENGINES[engine][1] or status not in STATUS:
            raise ValueError(f"Invalid engine, dimension or status for {name}")
        query = row.get("workload") == "query" or bool(row.get("ns_per_query"))
        key = (row.get("profile", "core"), row["preset"], row["threads"], query, dim, name)
        group = groups.setdefault(key, {}).setdefault(engine, [])
        if status == "passed":
            fields = ("ns_per_query",) if query else ("p50_ms", "p99_ms")
            if any(not math.isfinite(row[k]) or row[k] <= 0 for k in fields):
                raise ValueError(f"Invalid timing for {engine} {name}")
        else:
            failures.append((key, engine, STATUS[status], row.get("gate_reason", "")))
        group.append(row)
    return groups, failures


def cell(rows, query):
    # A failed repeat disqualifies the complete entry. Never select just the passing runs.
    rejected = [STATUS[r["status"]] for r in rows if r["status"] != "passed"]
    if rejected:
        return "/".join(sorted(set(rejected))), None
    field = "ns_per_query" if query else "p50_ms"
    value = median(r[field] for r in rows)
    if query:
        return f"PASS {value:.2f}", value
    p99 = median(r["p99_ms"] for r in rows)
    return f"PASS {value:.4f} / {p99:.4f}", value


def render(rows):
    groups, failures = aggregate(rows)
    if not groups:
        raise ValueError("No physics results")
    lines = ["# Cross-Engine Physics Benchmark", "", "Bold marks the lowest passing median when at least two engines qualify. A dash means the dimension does not apply."]
    previous = None
    for key, entries in sorted(groups.items()):
        profile, preset, threads, query, dim, name = key
        if key[:4] != previous:
            previous = key[:4]
            unit = "Queries (ns/query)" if query else "Simulation (p50 / p99 ms)"
            columns = [label for label, _ in ENGINES.values()]
            lines.extend(["", f"## {unit} / {threads}T / {profile} / {preset}", "",
                          "| Scenario | " + " | ".join(columns) + " |",
                          "|:---|" + "---:|" * len(columns)])
        cells = []
        for engine, (_, dims) in ENGINES.items():
            if engine in entries:
                cells.append(cell(entries[engine], query))
            else:
                cells.append(("MISSING" if dim in dims else "-", None))
        times = [t for _, t in cells if t is not None]
        values = [f"**{label}**" if len(times) >= 2 and t == min(times) else label
                  for label, t in cells]
        lines.append(f"| {escape(name)} | " + " | ".join(values) + " |")
    if failures:
        lines.extend(["", "## Excluded results", "", "| Scenario | Profile | Threads | Engine | Status | Reason |",
                      "|:---|:---|---:|:---|:---|:---|"])
        for key, engine, status, reason in sorted(failures):
            profile, preset, threads, _, _, name = key
            values = [name, f"{profile} / {preset}", threads, ENGINES[engine][0], status, reason]
            lines.append("| " + " | ".join(map(escape, values)) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        output = render(load(args.files))
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

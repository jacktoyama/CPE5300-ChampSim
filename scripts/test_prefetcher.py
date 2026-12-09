#!/usr/bin/env python3
"""Test the built prefetcher on four traces and save Excel rows.

Build it first; this script leaves the config alone. The defaults are LBM, MCF,
OMNeT++, and Perlbench. Pass a no-prefetch results.tsv with --baseline to get
speedup and L1D miss reduction.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACES = (
    "619.lbm_s-2676B.champsimtrace.xz",
    "605.mcf_s-472B.champsimtrace.xz",
    "620.omnetpp_s-141B.champsimtrace.xz",
    "600.perlbench_s-210B.champsimtrace.xz",
)
HEADERS = [
    "Trace Name", "Prefetcher and Location", "Warmup Instructions",
    "Simulation Instructions", "IPC", "Speedup", "cpu0_L1D LOAD ACCESS",
    "cpu0_L1D LOAD MISS", "L1D demand miss rate", "cpu0_L2C LOAD ACCESS",
    "cpu0_L2C LOAD MISS", "L2C demand miss rate", "LLC LOAD ACCESS",
    "LLC LOAD MISS", "LLC demand miss rate", "PREFETCH ISSUED",
    "PREFETCHES USEFUL", "Prefetch accuracy", "L1D LOAD MISS",
    "Prefetch coverage",
]


def instruction_count(value):
    match = re.fullmatch(r"(\d+)([kKmMbB]?)", value)
    if not match:
        raise argparse.ArgumentTypeError("use an integer or a suffix: 500K, 20M, 1B")
    return int(match[1]) * {"": 1, "K": 1000, "M": 1000000, "B": 1000000000}[match[2].upper()]


def trace_name(path):
    return path.name.split(".champsimtrace", 1)[0]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def prefetcher_name(value):
    if isinstance(value, dict):
        return value.get("class", value.get("path"))
    return value


def configuration_label(config):
    if config.get("num_cores", 1) != 1 or len(config.get("ooo_cpu", [{}])) != 1:
        raise ValueError("this spreadsheet exporter supports single-core configurations only")
    # Keep the comparison at L2.
    for level in ("L1I", "L1D", "LLC"):
        if prefetcher_name(config.get(level, {}).get("prefetcher", "no")) != "no":
            raise ValueError(f"disable {level} prefetching for an L2-only comparison")
    for core in config.get("ooo_cpu", []):
        if any("prefetcher" in core.get(level, {}) for level in ("L1I", "L1D", "L2C", "LLC")):
            raise ValueError("use top-level cache prefetcher settings, without per-core overrides")
    name = prefetcher_name(config.get("L2C", {}).get("prefetcher", "no"))
    return "None" if name == "no" else f"{name}, L2C"


def read_stats(path, expected_trace, target_instructions):
    phases = json.loads(path.read_text())
    simulations = [phase for phase in phases if phase["name"] == "Simulation"]
    if len(simulations) != 1:
        raise ValueError(f"expected one Simulation phase in {path}")
    phase = simulations[0]
    if [str(Path(t).resolve()) for t in phase["traces"]] != [str(expected_trace.resolve())]:
        raise ValueError(f"trace mismatch in {path}")
    roi = phase["roi"]
    if len(roi["cores"]) != 1:
        raise ValueError(f"expected one measured core in {path}")
    core = roi["cores"][0]
    if core["instructions"] < target_instructions or core["cycles"] <= 0:
        raise ValueError(f"simulation did not finish the requested instructions: {path}")

    result = {"ipc": core["instructions"] / core["cycles"]}
    for label, cache_name in (("l1", "cpu0_L1D"), ("l2", "cpu0_L2C"), ("llc", "LLC")):
        loads = roi[cache_name]["LOAD"]
        result[label + "_miss"] = loads["miss"][0]
        result[label + "_access"] = loads["hit"][0] + loads["miss"][0]
    result["issued"] = roi["cpu0_L2C"]["prefetch issued"]
    result["useful"] = roi["cpu0_L2C"]["useful prefetch"]
    return result


def load_baselines(path, warmup, instructions):
    if path is None:
        return {}
    baselines = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["Prefetcher and Location"] != "None":
                continue
            if int(row["Warmup Instructions"]) != warmup or int(row["Simulation Instructions"]) != instructions:
                raise ValueError("baseline warmup/simulation counts must match this run")
            name = row["Trace Name"]
            if name in baselines:
                raise ValueError(f"duplicate baseline for {name}")
            baselines[name] = {"ipc": float(row["IPC"]), "l1_miss": int(row["cpu0_L1D LOAD MISS"])}
    if not baselines:
        raise ValueError("baseline file must contain no-prefetch rows labelled None")
    return baselines


def spreadsheet_row(name, label, warmup, instructions, stats, baseline):
    speedup = ratio(stats["ipc"], baseline["ipc"]) if baseline else None
    coverage = ratio(baseline["l1_miss"] - stats["l1_miss"], baseline["l1_miss"]) if baseline else None
    if label == "None":
        speedup, coverage = 1, 0
    return [
        name, label, warmup, instructions, stats["ipc"], speedup,
        stats["l1_access"], stats["l1_miss"], ratio(stats["l1_miss"], stats["l1_access"]),
        stats["l2_access"], stats["l2_miss"], ratio(stats["l2_miss"], stats["l2_access"]),
        stats["llc_access"], stats["llc_miss"], ratio(stats["llc_miss"], stats["llc_access"]),
        stats["issued"], stats["useful"], ratio(stats["useful"], stats["issued"]),
        stats["l1_miss"], coverage,
    ]


def format_cell(value):
    if value is None:
        return "N/A"
    return f"{value:.10f}" if isinstance(value, float) else value


def write_rows(output, rows):
    for filename, header in (("results.tsv", True), ("rows.tsv", False)):
        temporary = output / (filename + ".tmp")
        with temporary.open("w", newline="") as target:
            writer = csv.writer(target, delimiter="\t")
            if header:
                writer.writerow(HEADERS)
            writer.writerows([[format_cell(cell) for cell in row] for row in rows])
        temporary.replace(output / filename)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace-dir", type=Path, default=Path.home() / "traces")
    parser.add_argument("--traces", nargs="+", help="override the four default trace filenames; relative to --trace-dir")
    parser.add_argument("--warmup", type=instruction_count, default=20000000, help="warmup instructions (default: 20M)")
    parser.add_argument("--instructions", type=instruction_count, default=50000000, help="measured instructions (default: 50M)")
    parser.add_argument("--binary", type=Path, default=ROOT / "bin/champsim", help="already-built simulator")
    parser.add_argument("--config", type=Path, default=ROOT / "champsim_config.json", help="configuration used to build that binary")
    parser.add_argument("--baseline", type=Path, help="results.tsv from a matching no-prefetch run")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / datetime.now().strftime("test_%Y%m%d_%H%M%S"))
    parser.add_argument("--resume", action="store_true", help="reuse completed runs in --output if binary, config and traces match")
    parser.add_argument("--dry-run", action="store_true", help="show the selection without running or creating files")
    args = parser.parse_args(argv)
    if args.instructions <= 0:
        parser.error("--instructions must be positive")

    binary, output = args.binary.expanduser().resolve(), args.output.expanduser().resolve()
    if not binary.is_file():
        raise ValueError(f"simulator not found: {binary}; configure and build first")
    config = json.loads(args.config.expanduser().read_text())
    label = configuration_label(config)
    traces = [(args.trace_dir.expanduser() / Path(name).expanduser()).resolve()
              for name in (args.traces or DEFAULT_TRACES)]
    missing = [str(trace) for trace in traces if not trace.is_file()]
    if missing:
        raise ValueError("missing traces (use --trace-dir or --traces):\n" + "\n".join(missing))
    if len({trace_name(t) for t in traces}) != len(traces):
        raise ValueError("trace names must be unique")
    baselines = load_baselines(args.baseline.expanduser() if args.baseline else None, args.warmup, args.instructions)
    if args.baseline and any(trace_name(t) not in baselines for t in traces):
        raise ValueError("the baseline file must contain every selected trace")

    print(f"Testing {label}: {len(traces)} traces, {args.warmup:,} warmup + {args.instructions:,} measured each", file=sys.stderr)
    print(f"Binary: {binary}\nOutput: {output}", file=sys.stderr)
    if label != "None" and not baselines:
        print("No baseline supplied: speedup and coverage will be N/A.", file=sys.stderr)
    if args.dry_run:
        for trace in traces:
            print(trace)
        return 0

    # Save the binary so a rebuild can't change a half-finished run.
    binary_bytes = binary.read_bytes()
    identity = {
        "schema": 1, "config": config, "warmup": args.warmup, "instructions": args.instructions,
        "binary_sha256": hashlib.sha256(binary_bytes).hexdigest(),
        "traces": [{"path": str(t), "size": t.stat().st_size, "mtime_ns": t.stat().st_mtime_ns} for t in traces],
    }
    manifest = output / "manifest.json"
    if manifest.exists():
        if not args.resume:
            raise ValueError("output already has a run; use a new --output or --resume")
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("cannot resume: binary, configuration, instruction counts or traces changed")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("output directory must be empty for a new run")
        output.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(identity, indent=2) + "\n")
    frozen_binary = output / "simulator"
    frozen_binary.write_bytes(binary_bytes)
    frozen_binary.chmod(0o755)

    rows = []
    for index, trace in enumerate(traces, 1):
        name = trace_name(trace)
        stats_path = output / (name + ".json")
        log_path = output / (name + ".log")
        print(f"[{index}/{len(traces)}] {name}" + (" (cached)" if stats_path.exists() else ""), file=sys.stderr, flush=True)
        if not stats_path.exists():
            temporary = stats_path.with_suffix(".json.tmp")
            command = [str(frozen_binary), "--warmup-instructions", str(args.warmup),
                       "--simulation-instructions", str(args.instructions), "--hide-heartbeat",
                       "--json", str(temporary), str(trace)]
            with log_path.open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError(f"simulation failed ({result.returncode}); inspect {log_path}")
            read_stats(temporary, trace, args.instructions)
            temporary.replace(stats_path)
        stats = read_stats(stats_path, trace, args.instructions)
        rows.append(spreadsheet_row(name, label, args.warmup, args.instructions, stats, baselines.get(name)))
        write_rows(output, rows)
        print(f"  IPC={stats['ipc']:.6f}, issued={stats['issued']:,}", file=sys.stderr, flush=True)

    # Print just the rows for Excel.
    csv.writer(sys.stdout, delimiter="\t").writerows([[format_cell(cell) for cell in row] for row in rows])
    print(f"Saved {output / 'rows.tsv'} (paste rows) and results.tsv (with headers).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed results are retained; rerun with --resume and the same --output.", file=sys.stderr)
        raise SystemExit(130)

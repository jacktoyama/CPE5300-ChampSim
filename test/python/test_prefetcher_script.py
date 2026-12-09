import contextlib
import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import test_prefetcher as runner


def phase(trace, instructions=5000, cycles=2500):
    cache = {"LOAD": {"hit": [60], "miss": [40]},
             "prefetch issued": 20, "useful prefetch": 12}
    return {"name": "Simulation", "traces": [str(trace)],
            "roi": {"cores": [{"instructions": instructions, "cycles": cycles}],
                    "cpu0_L1D": cache, "cpu0_L2C": cache, "LLC": cache}}


class PrefetcherScriptTests(unittest.TestCase):
    def test_instruction_suffixes(self):
        self.assertEqual(runner.instruction_count("20M"), 20000000)
        self.assertEqual(runner.instruction_count("500k"), 500000)

    def test_roi_selection_and_zero_denominators(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.champsimtrace.xz"
            path = Path(directory) / "stats.json"
            measured = phase(trace)
            warmup = phase(trace, instructions=100000, cycles=1)
            warmup["name"] = "Warmup"
            measured["roi"]["cpu0_L2C"]["prefetch issued"] = 0
            path.write_text(json.dumps([warmup, measured]))
            stats = runner.read_stats(path, trace, 5000)
            self.assertEqual(stats["ipc"], 2)
            row = runner.spreadsheet_row("trace", "stride, L2C", 1000, 5000, stats, None)
            self.assertEqual(len(row), len(runner.HEADERS))
            self.assertIsNone(row[5])  # No baseline means no speedup value.
            self.assertIsNone(row[17])  # Can't get accuracy without issued requests.
            self.assertEqual(row[6:9], [100, 40, 0.4])

    def test_matching_baseline_formulas(self):
        stats = {"ipc": 2, "issued": 20, "useful": 12,
                 "l1_access": 100, "l1_miss": 40, "l2_access": 50,
                 "l2_miss": 30, "llc_access": 30, "llc_miss": 20}
        row = runner.spreadsheet_row("trace", "stride, L2C", 1000, 5000, stats,
                                     {"ipc": 1.6, "l1_miss": 50})
        self.assertEqual(row[5], 1.25)
        self.assertEqual(row[17], 0.6)
        self.assertEqual(row[19], 0.2)

    def test_baseline_rejects_different_instruction_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.tsv"
            with path.open("w", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=runner.HEADERS, delimiter="\t")
                writer.writeheader()
                writer.writerow({"Trace Name": "trace", "Prefetcher and Location": "None",
                                 "Warmup Instructions": 1000, "Simulation Instructions": 5000,
                                 "IPC": 1.6, "cpu0_L1D LOAD MISS": 50})
            with self.assertRaisesRegex(ValueError, "must match"):
                runner.load_baselines(path, 1000, 50000)

    def test_rejects_incomplete_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.champsimtrace.xz"
            path = Path(directory) / "stats.json"
            path.write_text(json.dumps([phase(trace, instructions=4999)]))
            with self.assertRaisesRegex(ValueError, "did not finish"):
                runner.read_stats(path, trace, 5000)

    def test_four_rows_resume_and_preserve_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "binary"
            binary.write_bytes(b"test simulator")
            config = root / "config.json"
            original_config = '{"num_cores": 1, "L2C": {"prefetcher": "no"}}'
            config.write_text(original_config)
            for name in runner.DEFAULT_TRACES:
                (root / name).touch()
            output = root / "output"
            args = ["--binary", str(binary), "--config", str(config), "--trace-dir", str(root),
                    "--warmup", "1000", "--instructions", "5000", "--output", str(output)]

            def simulate(command, **kwargs):
                stats_path = Path(command[command.index("--json") + 1])
                stats_path.write_text(json.dumps([phase(Path(command[-1]))]))
                return subprocess.CompletedProcess(command, 0)

            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with mock.patch.object(runner.subprocess, "run", side_effect=simulate) as run:
                    self.assertEqual(runner.main(args), 0)
                    self.assertEqual(run.call_count, 4)
                    self.assertEqual(runner.main(args + ["--resume"]), 0)
                    self.assertEqual(run.call_count, 4)
                binary.write_bytes(b"different simulator")
                with self.assertRaisesRegex(ValueError, "cannot resume"):
                    runner.main(args + ["--resume"])

            self.assertEqual(config.read_text(), original_config)
            with (output / "results.tsv").open(newline="") as source:
                rows = list(csv.DictReader(source, delimiter="\t"))
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(float(row["Speedup"]) == 1 for row in rows))
            self.assertEqual(len((output / "rows.tsv").read_text().splitlines()), 4)


if __name__ == "__main__":
    unittest.main()

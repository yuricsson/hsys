#!/usr/bin/env python3
"""Configure, build, test, benchmark and generate the report in one step."""

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
RESULTS = ROOT / "results"
LOG = RESULTS / "log.txt"


def run(*command, check=True):
    """Runs a command, showing its output and appending it to the log."""
    command = [str(part) for part in command]
    line = "+ " + " ".join(command)
    print(line, flush=True)
    with open(LOG, "ab") as log:
        log.write((line + "\n").encode("utf-8"))
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            for chunk in process.stdout:
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
                log.write(chunk)
    if check and process.returncode:
        raise SystemExit(f"command failed with code {process.returncode}; "
                         f"see {LOG}")
    return process.returncode


def output(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def executable(name):
    suffix = ".exe" if sys.platform == "win32" else ""
    found = list(BUILD.rglob(name + suffix))
    if not found:
        raise SystemExit(f"{name} was not built")
    return found[0]


def cpu_name():
    if sys.platform == "win32":
        import winreg
        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            return winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    if info.exists():
        match = re.search(r"model name\s*:\s*(.+)", info.read_text())
        if match:
            return match.group(1).strip()
    return platform.processor()


def system_info():
    gpu = output("nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader")
    release = re.search(r"release ([\d.]+)", output("nvcc", "--version"))
    return {
        "cpu": cpu_name(),
        "gpu": gpu.splitlines()[0] if gpu else "",
        "nvcc": release.group(1) if release else "",
        "os": f"{platform.system()} {platform.release()}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=int, choices=(1, 2), default=1,
                        help="number of the practical work")
    parser.add_argument("--student", help="name for the title page")
    parser.add_argument("--group", help="group for the title page")
    parser.add_argument("--repo", help="repository URL")
    parser.add_argument("--gpu-bandwidth", type=float,
                        help="peak GPU memory bandwidth from the spec, GB/s")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()

    for tool in ("cmake", "ninja", "nvcc", "nvidia-smi"):
        if not shutil.which(tool):
            raise SystemExit(f"'{tool}' is not in PATH (see README.md)")
    global RESULTS, LOG
    if args.work != 1:
        RESULTS = RESULTS / f"work{args.work}"
        LOG = RESULTS / "log.txt"
    RESULTS.mkdir(parents=True, exist_ok=True)
    # Results of an earlier run must never end up in a new report.
    for stale in ("tests.xml", "benchmarks.json", "leaks.log", "log.txt"):
        (RESULTS / stale).unlink(missing_ok=True)

    run("cmake", "-S", ".", "-B", "build", "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release")
    run("cmake", "--build", "build")

    tests = executable(f"work{args.work}_tests")
    failed = run(tests, f"--gtest_output=xml:{RESULTS / 'tests.xml'}",
                 check=False)
    if failed:
        raise SystemExit("tests failed: fix them before benchmarking")

    sanitizer = shutil.which("compute-sanitizer")
    if sanitizer:
        # One test provokes an allocation error on purpose, hence the
        # API error reports are switched off.
        run(sanitizer, "--leak-check", "full", "--report-api-errors", "no",
            "--log-file", RESULTS / "leaks.log", tests, "--gtest_brief=1", check=False)

    run(executable(f"work{args.work}_benchmarks"),
        f"--benchmark_repetitions={args.repetitions}",
        f"--benchmark_out={RESULTS / 'benchmarks.json'}",
        "--benchmark_out_format=json")

    (RESULTS / "system.json").write_text(
        json.dumps(system_info(), ensure_ascii=False, indent=2),
        encoding="utf-8")

    command = [
        sys.executable, ROOT / f"work{args.work}/scripts/make_report.py",
        "--tests", RESULTS / "tests.xml",
        "--system", RESULTS / "system.json",
    ]
    options = ["student", "group", "repo"]
    if args.work == 1:
        command += ["--benchmarks", RESULTS / "benchmarks.json",
                    "--out-dir", RESULTS, "--out", RESULTS / "report.docx"]
        options.append("gpu_bandwidth")
    else:
        command += ["--bench", RESULTS / "benchmarks.json",
                    "--output", RESULTS / "report.docx"]
    if (RESULTS / "leaks.log").exists():
        command += ["--leak-log", RESULTS / "leaks.log"]
    for option in options:
        value = getattr(args, option)
        if value is not None:
            command += ["--" + option.replace("_", "-"), value]
    run(*command)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
High-level automation wrapper for model accuracy and profiling runs.

The workflow:
1. Parse model metadata (CSV/XLSX) to identify `model_id` and `model_size`.
2. Generate per-model benchmark configuration YAMLs (mirroring config_profile.yaml).
3. Launch benchmark runs (optionally inside Docker) via benchNap/run_main.py.
4. Collect result summaries into ./data and trigger traceMap report generation
   using the newly created profiling traces (prefill/decoder).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import yaml

# Optional Excel support is loaded lazily

_SENSITIVE_ENV_PREFIXES = ("HF_TOKEN=",)


def _redact_command(cmd: Sequence[str]) -> List[str]:
    """Obscure sensitive environment variable values for display."""
    redacted: List[str] = []
    for part in cmd:
        if any(part.startswith(prefix) for prefix in _SENSITIVE_ENV_PREFIXES):
            prefix = part.split("=", 1)[0]
            redacted.append(f"{prefix}=***")
        else:
            redacted.append(part)
    return redacted


def _normalize_header(value: Optional[str]) -> str:
    if value is None:
        return ""
    return value.strip().lower().replace(" ", "_")


def _coerce_float(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        raise ValueError("Missing numeric value")
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError("Empty numeric value")
    cleaned = cleaned.replace(",", "")
    return float(cleaned)


def read_model_info(path: Path) -> List[Tuple[str, float]]:
    """Return list of (model_id, model_size) from CSV or Excel."""
    if not path.is_file():
        raise FileNotFoundError(f"Model info file not found: {path}")

    suffix = path.suffix.lower()
    entries: List[Tuple[str, float]] = []

    if suffix == ".csv":
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                normalized = {_normalize_header(k): v for k, v in row.items()}
                model_id = normalized.get("model_id") or normalized.get("model")
                if not model_id:
                    raise KeyError("CSV must contain a 'model_id' column")
                size_raw = (
                    normalized.get("model_size(gb)")
                    or normalized.get("model_size")
                    or normalized.get("size_gb")
                )
                if size_raw is None:
                    raise KeyError("CSV must contain a model size column such as 'model_size(GB)'")
                entries.append((model_id.strip(), _coerce_float(size_raw)))
        return entries

    if suffix in {".xlsx", ".xlsm", ".xls"}:
        try:
            from openpyxl import load_workbook  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ModuleNotFoundError(
                "Reading Excel files requires 'openpyxl'. Install it to use XLS/XLSX inputs."
            ) from exc

        workbook = load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.active
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            return entries
        headers = [_normalize_header(cell) for cell in rows[0]]
        header_map = {header: idx for idx, header in enumerate(headers)}
        model_col = header_map.get("model_id") or header_map.get("model")
        size_col = (
            header_map.get("model_size(gb)")
            or header_map.get("model_size")
            or header_map.get("size_gb")
        )
        if model_col is None or size_col is None:
            raise KeyError("Excel sheet must have 'model_id' and 'model_size(GB)' headers")

        for row in rows[1:]:
            if row is None:
                continue
            model_id = row[model_col]
            size_value = row[size_col] if size_col < len(row) else None
            if model_id is None:
                continue
            entries.append((str(model_id).strip(), _coerce_float(size_value)))
        return entries

    raise ValueError(f"Unsupported model info file type: {path.suffix}")


def infer_tensor_parallel(size_gb: float) -> int:
    """Heuristic tensor parallel size based on model size."""
    if size_gb <= 100:
        return 1
    if size_gb <= 200:
        return 2
    if size_gb <= 400:
        return 4
    if size_gb <= 800:
        return 8
    return 16


def sanitize_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def create_config_yaml(
    target_dir: Path,
    model_id: str,
    backend: str,
    tp_size: int,
) -> Path:
    """Write a config YAML mirroring config_profile.yaml structure."""
    target_dir.mkdir(parents=True, exist_ok=True)
    model_tag = sanitize_name(model_id.split("/")[-1])
    config_data = {
        "model_configs": [
            {
                "model": model_id,
                "tp": tp_size,
                "backend": backend,
                "accuracy": 1,
                "profile": 1,
                "compilation_config": 0,
                "extra_args": "",
                "client": {
                    "isl_osl": [[100, 1], [1, 100]],
                    "max_concurrency": [1],
                },
            }
        ]
    }
    output_path = target_dir / f"{backend}_{model_tag}.yaml"
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config_data, handle, sort_keys=False)
    return output_path


def snapshot_paths(paths: Iterable[Path]) -> Set[Path]:
    collected: Set[Path] = set()
    for candidate in paths:
        if candidate.exists():
            for item in candidate.glob("**/*"):
                if item.is_file() or item.is_dir():
                    collected.add(item.resolve())
    return collected


def list_summary_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.glob("benchmark_summary_*.csv") if p.is_file())


def collect_new_summary_files(before: Set[Path], summary_root: Path) -> List[Path]:
    current = {p.resolve() for p in list_summary_files(summary_root)}
    new_items = sorted(current - before, key=lambda p: p.stat().st_mtime)
    return new_items


def collect_new_profile_dirs(before: Set[Path], profile_root: Path) -> List[Path]:
    if not profile_root.exists():
        return []
    current = {p.resolve() for p in profile_root.iterdir() if p.is_dir()}
    new_dirs = sorted(current - before, key=lambda p: p.stat().st_mtime)
    return new_dirs


def aggregate_summary_csv(files: Sequence[Path], output_dir: Path, filename: str) -> Optional[Path]:
    if not files:
        return None

    fieldnames: List[str] = []
    rows: List[Dict[str, str]] = []
    all_keys: Set[str] = set()
    for file_path in files:
        with file_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not fieldnames:
                fieldnames = reader.fieldnames or []
            for row in reader:
                if row:
                    rows.append(row)
                    all_keys.update(row.keys())

    if all_keys and set(fieldnames) != all_keys:
        missing = sorted(key for key in all_keys if key not in fieldnames)
        fieldnames.extend(missing)

    if not rows or not fieldnames:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / filename
    with combined_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return combined_path


def run_trace_map(profile_dir: Path, output_dir: Path) -> Optional[Tuple[Path, Path]]:
    trace_files = sorted(
        [
            p
            for p in profile_dir.glob("*.json*")
            if p.is_file()
        ],
        key=lambda p: p.stat().st_mtime,
    )
    if len(trace_files) < 2:
        return None

    prefill, decode = trace_files[0], trace_files[-1]
    output_stem = sanitize_name(profile_dir.name)
    output_dir.mkdir(parents=True, exist_ok=True)
    excel_path = output_dir / f"{output_stem}.xlsx"
    html_path = output_dir / f"{output_stem}.html"

    script_path = Path("traceMap") / "main.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"traceMap main.py not found at {script_path}")

    cmd = [
        sys.executable,
        str(script_path),
        "--trace1",
        str(prefill),
        "--trace2",
        str(decode),
        "--name1",
        "Prefill",
        "--name2",
        "Decode",
        "--csv",
        str(excel_path),
        "--output",
        str(html_path),
    ]
    subprocess.run(cmd, check=True)
    return excel_path, html_path


def build_docker_command(
    device: str,
    hf_dir: Optional[Path],
    image: str,
    backend: str,
    inner_command: str,
    workspace: Optional[Path] = None,
    hf_token: Optional[str] = None,
) -> List[str]:
    workspace = workspace or Path.cwd()
    home = Path.home()

    base = ["docker", "run", "--rm", "--ipc=host", "--network=host"]
    if device == "nv":
        base.extend(["--gpus", "all", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864"])
    elif device == "amd":
        base.extend(["--cap-add=SYS_PTRACE", "--security-opt", "seccomp=unconfined"])
        base.extend(["--device=/dev/kfd", "--device=/dev/dri", "--group-add", "video"])
    else:
        raise ValueError("Device must be either 'amd' or 'nv'")

    base.extend(["-v", f"{workspace.resolve()}:/workspace", "-w", "/workspace"])
    if hf_dir:
        base.extend(["-v", f"{hf_dir.resolve()}:/hf_cache", "--env", "HUGGINGFACE_HUB_CACHE=/hf_cache"])
    ssh_dir = home / ".ssh"
    if ssh_dir.exists():
        base.extend(["-v", f"{ssh_dir.resolve()}:/root/.ssh"])

    # Align with launch_docker expectations
    base.extend(["--env", f"BACKEND={backend}"])

    if hf_token:
        base.extend(["--env", f"HF_TOKEN={hf_token}"])

    base.extend(["--entrypoint", "/bin/bash", image, "-lc", inner_command])
    return base


@dataclass
class AutomationArgs:
    model_info: Path
    backend: str
    gpu: str
    docker_image: Optional[str]
    device: str
    hf_dir: Optional[Path]
    hf_token: Optional[str]
    skip_docker: bool
    test_run: bool
    parallel: bool
    manual_ports: bool
    git_upload: bool


def parse_args() -> AutomationArgs:
    parser = argparse.ArgumentParser(description="Automate accuracy check and profiling pipeline.")
    parser.add_argument("--model-info", required=True, type=Path, help="CSV/XLSX file with model_id and model_size.")
    parser.add_argument("--backend", required=True, choices=["vllm", "sglang"], help="Benchmark backend.")
    parser.add_argument("--gpu", required=True, help="GPU identifier used for organizing run outputs.")
    parser.add_argument("--docker-image", type=str, help="Docker image to use (optional; defaults based on backend/device).")
    parser.add_argument("--device", choices=["amd", "nv"], default="nv", help="Target device for docker launch.")
    parser.add_argument("--hf-dir", type=Path, help="Path to HuggingFace cache directory for docker mount.")
    parser.add_argument(
        "--hf-token",
        type=str,
        help="Optional Hugging Face token injected as HF_TOKEN for benchmark runs.",
    )
    parser.add_argument(
        "--skip-docker",
        action="store_true",
        help="Skip docker execution and run locally (assumes dependencies available).",
    )
    parser.add_argument("--test-run", action="store_true", help="Pass --test-run to benchNap/run_main.py.")
    parser.add_argument("--parallel", action="store_true", help="Pass --parallel to benchNap/run_main.py.")
    parser.add_argument("--manual-ports", action="store_true", help="Pass --manual-ports to benchNap/run_main.py.")
    parser.add_argument("--git", action="store_true", dest="git_upload", help="Enable git upload flag for run_main.py.")
    args_ns = parser.parse_args()

    return AutomationArgs(
        model_info=args_ns.model_info,
        backend=args_ns.backend.lower(),
        gpu=args_ns.gpu,
        docker_image=args_ns.docker_image,
        device=args_ns.device,
        hf_dir=args_ns.hf_dir,
        hf_token=args_ns.hf_token,
        skip_docker=args_ns.skip_docker,
        test_run=args_ns.test_run,
        parallel=args_ns.parallel,
        manual_ports=args_ns.manual_ports,
        git_upload=args_ns.git_upload,
    )


class AutomationRunner:
    def __init__(self, args: AutomationArgs):
        self.args = args
        self.backend = args.backend.lower()
        self.gpu = args.gpu
        self.workspace = Path.cwd()
        self.benchnap_dir = self.workspace / "benchNap"
        self.config_dir = self.benchnap_dir / "generated_configs"
        self.summary_dir = self.benchnap_dir / "results_summary"
        self.profile_dir = self.benchnap_dir / "results_profile"
        self.data_dir = self.workspace / "data"
        self.run_date = dt.datetime.now().strftime("%Y%m%d")
        self.session_dir = self.data_dir / self.run_date
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.accuracy_output_dir = self.session_dir / "accuracy"
        self.profile_output_dir = self.session_dir / "profile"
        self.accuracy_output_dir.mkdir(parents=True, exist_ok=True)
        self.profile_output_dir.mkdir(parents=True, exist_ok=True)

        try:
            launch_module = importlib.import_module("benchNap.launch_docker")
            self._get_default_image = getattr(launch_module, "get_default_image")
        except (ModuleNotFoundError, AttributeError) as exc:
            raise RuntimeError("Unable to import benchNap.launch_docker utilities") from exc

    def record_docker_metadata(self, docker_image: str, docker_cmd: Sequence[str]) -> Path:
        """Persist docker metadata inside benchNap for run_main consumption."""
        metadata = {
            "image": docker_image,
            "timestamp": dt.datetime.now().isoformat(),
            "device": self.args.device,
            "backend": self.backend,
            "docker_cmd": " ".join(docker_cmd),
        }
        target = self.benchnap_dir / "docker_image.yaml"
        with target.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(metadata, handle)
        return target

    def resolve_docker_image(self) -> Optional[str]:
        if self.args.skip_docker:
            return None
        if self.args.docker_image:
            return self.args.docker_image
        return self._get_default_image(self.args.device, self.backend)

    def generate_configs(self, entries: Sequence[Tuple[str, float]]) -> List[Path]:
        configs = []
        for model_id, size in entries:
            tp_value = infer_tensor_parallel(size)
            cfg = create_config_yaml(self.config_dir, model_id, self.backend, tp_value)
            configs.append(cfg)
            print(f"[SYSTEM] Generated config: {cfg} (tp={tp_value})")
        return configs

    def run_config(self, config_path: Path, docker_image: Optional[str]) -> None:
        config_rel = config_path.relative_to(self.benchnap_dir)
        args = ["python3", "run_main.py", "--config", str(config_rel)]
        if self.args.test_run:
            args.append("--test-run")
        if self.args.parallel:
            args.append("--parallel")
        if self.args.manual_ports:
            args.append("--manual-ports")
        if self.args.git_upload:
            args.append("--git")

        if docker_image and not self.args.skip_docker:
            inner_cmd = f"cd /workspace/benchNap && {' '.join(shlex.quote(part) for part in args)}"
            docker_cmd = build_docker_command(
                self.args.device,
                self.args.hf_dir,
                docker_image,
                self.backend,
                inner_cmd,
                workspace=self.workspace,
                hf_token=self.args.hf_token,
            )
            printable_cmd = _redact_command(docker_cmd)
            print(f"[SYSTEM] Launching docker run: {' '.join(printable_cmd)}")
            self.record_docker_metadata(docker_image, docker_cmd)
            subprocess.run(docker_cmd, check=True)
        else:
            print(f"[SYSTEM] Running locally: {' '.join(args)} (cwd=benchNap)")
            env = None
            if self.args.hf_token:
                env = os.environ.copy()
                env["HF_TOKEN"] = self.args.hf_token
            subprocess.run(args, cwd=self.benchnap_dir, check=True, env=env)

    def build_summary_filename(self, model_id: str) -> str:
        backend_part = self.backend.upper()
        gpu_part = sanitize_name(self.gpu).replace("-", "_").lower()
        gpu_part = gpu_part.strip("_") or "gpu"
        model_token = model_id.replace("/", "_")
        model_part = sanitize_name(model_token).replace("-", "_").lower()
        model_part = model_part.strip("_") or "model"
        return f"{backend_part}_{gpu_part}_{model_part}_{self.run_date}.csv"

    def process_profiles(self, new_profile_dirs: List[Path], output_dir: Path) -> List[Tuple[Path, Path]]:
        outputs: List[Tuple[Path, Path]] = []
        for profile_dir in new_profile_dirs:
            result = run_trace_map(profile_dir, output_dir)
            if result:
                excel_path, html_path = result
                print(f"[SYSTEM] Generated traceMap outputs: {excel_path}, {html_path}")
                outputs.append(result)
        return outputs

    def run(self) -> None:
        models = read_model_info(self.args.model_info)
        if not models:
            print("[SYSTEM] No models found in model info file.")
            return

        docker_image = self.resolve_docker_image()
        configs = self.generate_configs(models)

        for (model_id, _), config in zip(models, configs):
            summary_before = snapshot_paths([self.summary_dir])
            profile_before = snapshot_paths([self.profile_dir])

            try:
                self.run_config(config, docker_image)
            except subprocess.CalledProcessError as exc:
                print(f"[ERROR] Benchmark failed for {config}: {exc}")
                continue

            new_summaries = collect_new_summary_files(summary_before, self.summary_dir)
            summary_filename = self.build_summary_filename(model_id)
            combined_summary = aggregate_summary_csv(new_summaries, self.accuracy_output_dir, summary_filename)
            if combined_summary:
                print(f"[SYSTEM] Combined summary saved to {combined_summary}")
            elif new_summaries:
                print(f"[WARN] Unable to combine summary CSV files for {model_id}.")
            else:
                print(f"[SYSTEM] No new summary CSV files detected for {model_id}.")

            new_profiles = collect_new_profile_dirs(profile_before, self.profile_dir)
            if new_profiles:
                self.process_profiles(new_profiles, self.profile_output_dir)
            else:
                print(f"[SYSTEM] No new profiling directories detected for {model_id}.")


def main() -> None:
    args = parse_args()
    runner = AutomationRunner(args)
    runner.run()


if __name__ == "__main__":
    main()

import os
import csv
import time
import signal
import queue
import threading
import subprocess
from datetime import datetime
import yaml
import gzip
from kill_process import get_kfd_pids_with_vram, kill_pids
import argparse
import torch
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
import json
import sys
import shutil
import tempfile
import shlex
from pathlib import Path

def load_docker_metadata() -> Dict[str, Any]:
    """Load docker metadata from docker_image.yaml if available."""
    try:
        with open("docker_image.yaml", "r") as f:
            data = yaml.safe_load(f) or {}
            return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"[SYSTEM] Could not load docker metadata: {e}")
        return {}


# Server ready messages for different backends
SERVER_READY_MESSAGES = {
    "vllm": "Application startup complete.",
    "sglang": "The server is fired up and ready to roll!"
}

CLIENT_DONE_MESSAGE = "Benchmark ended and parsing data to json"
BASE_PORT = 9090
SCRIPT_DIR = Path(__file__).resolve().parent


@dataclass
class BenchmarkResult:
    """Data class to store benchmark results"""
    model: str
    tp: int
    backend: str
    benchmark_status: str
    start_time: datetime
    end_time: datetime
    duration_sec: float
    # Optional fields with defaults must come after required fields
    accuracy_status: Optional[str] = None
    accuracy_metric: Optional[float] = None  # New field for exact_match,flexible-extract value
    docker_image: Optional[str] = None
    server_cmd: Optional[str] = None
    docker_cmd: Optional[str] = None
    client_cmd: Optional[str] = None
    accuracy_cmd: Optional[str] = None  # New field for accuracy command
    failure_reason: Optional[str] = None
    port: Optional[int] = None
    gpu_indices: Optional[List[int]] = None
    manual_port: Optional[int] = None
    

class OutputStreamer:
    """Handles output streaming for subprocesses"""
    
    @staticmethod
    def stream_output(proc, q, prefix):
        for line in iter(proc.stdout.readline, ''):
            print(f"[{prefix}] {line}", end='')
            q.put(line)
        proc.stdout.close()


class ProcessManager:
    """Manages process lifecycle operations"""
    
    @staticmethod
    def safe_terminate(proc, model_tag):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=10)
            print(f"[{model_tag}-SERVER] Terminated cleanly.")
        except Exception as e:
            print(f"[{model_tag}-SERVER] Force killing... {e}")
            proc.kill()
            proc.wait()

    @staticmethod
    def kill_previous_run():
        print("[SYSTEM] Killing existing vLLM/SGLang processes...")
        
        # Detect GPU environment
        try:
            # Check for NVIDIA GPUs first
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                print("[SYSTEM] NVIDIA GPU environment detected")
                ProcessManager._kill_nvidia_processes()
            else:
                raise FileNotFoundError("nvidia-smi not found")
        except (FileNotFoundError, subprocess.TimeoutExpired):
            try:
                # Fallback to ROCm
                result = subprocess.run(['rocm-smi'], capture_output=True, text=True, timeout=10)
                if result.returncode == 0:
                    print("[SYSTEM] ROCm GPU environment detected")
                    ProcessManager._kill_rocm_processes()
                else:
                    print("[SYSTEM] No GPU monitoring tools found, using generic process kill")
                    ProcessManager._kill_generic_processes()
            except (FileNotFoundError, subprocess.TimeoutExpired):
                print("[SYSTEM] No GPU monitoring tools found, using generic process kill")
                ProcessManager._kill_generic_processes()
        
        time.sleep(5)

    @staticmethod
    def _kill_nvidia_processes():
        """Kill GPU processes on NVIDIA systems"""
        try:
            # Get processes using GPU
            result = subprocess.run([
                'nvidia-smi', '--query-compute-apps=pid,process_name', 
                '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0 and result.stdout.strip():
                gpu_pids = []
                for line in result.stdout.strip().split('\n'):
                    if line.strip():
                        try:
                            pid_str = line.split(',')[0].strip()
                            pid = int(pid_str)
                            gpu_pids.append(pid)
                        except (ValueError, IndexError):
                            continue
                
                if gpu_pids:
                    print(f"[SYSTEM] Found GPU processes with PIDs: {gpu_pids}")
                    ProcessManager._kill_pids(gpu_pids)
                else:
                    print("[SYSTEM] No GPU processes found")
            
            # Also kill by process name patterns
            ProcessManager._kill_by_name_patterns()
            
            # Show GPU status
            os.system("nvidia-smi")
            
        except Exception as e:
            print(f"[SYSTEM] Error in NVIDIA process cleanup: {e}")
            ProcessManager._kill_generic_processes()

    @staticmethod
    def _kill_rocm_processes():
        """Kill GPU processes on ROCm systems (original logic)"""
        try:
            # Import the original ROCm-specific function
            from kill_process import get_kfd_pids_with_vram, kill_pids
            pids = get_kfd_pids_with_vram()    
            kill_pids(pids)
            os.system("rocm-smi")
        except ImportError:
            print("[SYSTEM] ROCm kill_process module not available, using generic cleanup")
            ProcessManager._kill_generic_processes()
        except Exception as e:
            print(f"[SYSTEM] Error in ROCm process cleanup: {e}")
            ProcessManager._kill_generic_processes()

    @staticmethod
    def _kill_generic_processes():
        """Kill processes by name patterns (fallback method)"""
        ProcessManager._kill_by_name_patterns()

    @staticmethod
    def _kill_by_name_patterns():
        """Kill processes matching vLLM/SGLang patterns"""
        patterns = [
            'vllm.entrypoints.openai.api_server',
            'sglang.launch_server',
            'vllm serve', 
            'VLLM::EngineCor',           
        ]
        
        killed_pids = []
        
        for pattern in patterns:
            try:
                # Use pgrep to find matching processes
                result = subprocess.run([
                    'pgrep', '-f', pattern
                ], capture_output=True, text=True)
                
                if result.returncode == 0 and result.stdout.strip():
                    pids = [int(pid.strip()) for pid in result.stdout.strip().split('\n') if pid.strip().isdigit()]
                    if pids:
                        print(f"[SYSTEM] Found processes matching '{pattern}': {pids}")
                        killed_pids.extend(pids)
                        ProcessManager._kill_pids(pids)
                        
            except Exception as e:
                print(f"[SYSTEM] Error searching for pattern '{pattern}': {e}")
        
        if not killed_pids:
            print("[SYSTEM] No vLLM/SGLang processes found to kill")

    @staticmethod
    def _kill_pids(pids):
        """Kill processes by PID list"""
        if not pids:
            return
            
        for pid in pids:
            try:
                # Try graceful termination first
                os.kill(pid, signal.SIGTERM)
                print(f"[SYSTEM] Sent SIGTERM to PID {pid}")
            except ProcessLookupError:
                print(f"[SYSTEM] PID {pid} already terminated")
            except PermissionError:
                print(f"[SYSTEM] Permission denied killing PID {pid}")
            except Exception as e:
                print(f"[SYSTEM] Error terminating PID {pid}: {e}")
        
        # Wait a moment for graceful shutdown
        time.sleep(3)
        
        # Force kill any remaining processes
        for pid in pids:
            try:
                # Check if process still exists
                os.kill(pid, 0)  # This will raise ProcessLookupError if process doesn't exist
                # Process still exists, force kill
                os.kill(pid, signal.SIGKILL)
                print(f"[SYSTEM] Force killed PID {pid}")
            except ProcessLookupError:
                # Process is gone, which is what we want
                pass
            except Exception as e:
                print(f"[SYSTEM] Error force killing PID {pid}: {e}")
        
        # Final check - print remaining processes
        ProcessManager._print_remaining_processes()

    @staticmethod
    def _print_remaining_processes():
        """Print remaining processes for debugging"""
        try:
            result = subprocess.run(['ps', 'aux'], capture_output=True, text=True)
            if result.returncode == 0:
                print("[SYSTEM] Remaining processes:")
                for line in result.stdout.strip().split('\n'):
                    if line.strip():
                        print(f"  {line.strip()}")
            else:
                print("[SYSTEM] Failed to list processes")
        except Exception as e:
            print(f"[SYSTEM] Error listing remaining processes: {e}")


class AccuracyEvaluator:
    """Handles accuracy evaluation using lm_eval"""
    
    def __init__(self, test_run: bool = False):
        self.test_run = test_run
        self.failure_reason = None
        self.accuracy_metric = None  # Store the accuracy metric value
        self.accuracy_cmd = None  # Store the accuracy command
        self.output_dir: Optional[str] = None  # Track last planned output directory

    def check_lm_eval_installation(self) -> bool:
        """Check if lm_eval is properly installed"""
        try:
            result = subprocess.run(
                ["lm_eval", "--help"], 
                capture_output=True, 
                text=True, 
                timeout=10
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
            return False

    def build_accuracy_command(self, config: Dict[str, Any], port: int) -> Optional[Tuple[List[str], str, str]]:
        """Prepare the accuracy command without executing it."""
        self.failure_reason = None

        model_tag = config["model"].split("/")[-1].strip()
        backend = config.get("backend", "vllm").lower()

        # Prepare output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"./results_accuracy/{backend.upper()}_{model_tag}_{timestamp}"
        self.output_dir = output_dir

        base_url = f"http://localhost:{port}/v1/completions"

        if backend == "vllm":
            model_args = {
                "model": config["model"],
                "base_url": base_url,
                "num_concurrent": 256,
                "max_retries": 10,
                "max_gen_toks": 2048
            }
        elif backend == "sglang":
            model_args = {
                "base_url": base_url,
                "model": config["model"],
                "num_concurrent": 256,
                "max_retries": 10,
                "max_gen_toks": 2048
            }
        else:
            self.failure_reason = f"Unsupported backend for accuracy evaluation: {backend}"
            return None

        model_args_str = json.dumps(model_args)

        cmd = [
            "lm_eval",
            "--model", "local-completions",
            "--model_args", model_args_str,
            "--tasks", config.get("accuracy_tasks", "gsm8k"),
            "--batch_size", "auto",
            "--num_fewshot", "5",
            "--output_path", output_dir,
            "--limit", "128",
            config.get("apply_chat_template", ""),
        ]
        cmd = [arg for arg in cmd if arg]

        self.accuracy_cmd = " ".join(cmd)
        return cmd, output_dir, base_url

    def run_accuracy_eval(self, config: Dict[str, Any], port: int, gpu_indices: Optional[List[int]] = None) -> bool:
        """Run accuracy evaluation using lm_eval with base_url to existing server"""
        model_tag = config["model"].split("/")[-1].strip()

        plan = self.build_accuracy_command(config, port)
        if plan is None:
            return False

        cmd, output_dir, base_url = plan

        os.makedirs(output_dir, exist_ok=True)

        print(f"[{model_tag}-ACCURACY] Running accuracy evaluation via {base_url}: {self.accuracy_cmd}")

        # Setup environment
        env = os.environ.copy()
        if gpu_indices:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
        
        if "env" in config:
            for key, value in config["env"].items():
                env[key] = str(value)
        
        if self.test_run:
            print(f"[{model_tag}-ACCURACY] Test run - skipping actual evaluation")
            # For test run, create a mock result
            self.accuracy_metric = 0.064  # Mock value
            return True
        
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env
            )

            output_lines = []
            for line in proc.stdout:
                print(f"[{model_tag}-ACCURACY] {line}", end="")
                output_lines.append(line.strip())

            proc.wait()
            
            if proc.returncode == 0:
                print(f"[{model_tag}-ACCURACY] ✅ Accuracy evaluation completed successfully!")

                # Extract the accuracy metric from results
                if self.output_dir:
                    self.accuracy_metric = self.extract_accuracy_metric(self.output_dir, model_tag)

                return True
            else:
                # Capture error details from last few lines
                error_info = ' '.join(output_lines[-3:]) if output_lines else "Unknown error"
                self.failure_reason = f"lm_eval failed with code {proc.returncode}: {error_info}"
                print(f"[{model_tag}-ACCURACY] Accuracy evaluation failed with return code {proc.returncode}")
                return False
                
        except Exception as e:
            self.failure_reason = f"lm_eval exception: {str(e)}"
            print(f"[{model_tag}-ACCURACY] Error during accuracy evaluation: {e}")
            return False

    def extract_accuracy_metric(self, results_dir: str, model_tag: str) -> Optional[float]:
        """Extract exact_match,flexible-extract value from lm_eval results JSON"""
        try:
            # Find the most recent results JSON file
            if not os.path.exists(results_dir):
                print(f"[{model_tag}-ACCURACY] Results directory not found: {results_dir}")
                return None
            
            json_files = [f for f in os.listdir(results_dir) if f.startswith("results_") and f.endswith(".json")]
            if not json_files:
                print(f"[{model_tag}-ACCURACY] No results JSON files found in {results_dir}")
                return None
            
            # Get the most recent results file
            json_files.sort(key=lambda x: os.path.getmtime(os.path.join(results_dir, x)), reverse=True)
            latest_file = json_files[0]
            results_file = os.path.join(results_dir, latest_file)
            
            print(f"[{model_tag}-ACCURACY] Extracting metrics from: {latest_file}")
            
            with open(results_file, 'r') as f:
                data = json.load(f)            
            
            
            # Navigate to results -> gsm8k -> exact_match,flexible-extract
            if 'results' in data and 'gsm8k' in data['results']:
                gsm8k_results = data['results']['gsm8k']
                if 'exact_match,flexible-extract' in gsm8k_results:
                    metric_value = gsm8k_results['exact_match,flexible-extract']
                    print(f"[{model_tag}-ACCURACY] Found exact_match,flexible-extract: {metric_value}")
                    return float(metric_value)
                else:
                    print(f"[{model_tag}-ACCURACY] exact_match,flexible-extract not found in results")
                    print(f"[{model_tag}-ACCURACY] Available keys: {list(gsm8k_results.keys())}")
            else:
                print(f"[{model_tag}-ACCURACY] Expected results structure not found")
                if 'results' in data:
                    print(f"[{model_tag}-ACCURACY] Available tasks: {list(data['results'].keys())}")
            
            return None
            
        except Exception as e:
            print(f"[{model_tag}-ACCURACY] Error extracting accuracy metric: {e}")
            return None

class ResultsManager:
    """Handles result logging and CSV generation"""
    
    def __init__(self, enable_git_upload: bool = False):
        self.summary_log: List[BenchmarkResult] = []
        self.summary_lock = threading.Lock()
        self.enable_git_upload = enable_git_upload
        
        # Initialize summary file immediately
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.summary_filename = f"results_summary/benchmark_summary_{timestamp}.csv"
        os.makedirs(os.path.dirname(self.summary_filename), exist_ok=True)
        self._initialize_csv_file()        
        

    def _initialize_csv_file(self):
        """Initialize CSV file with headers"""
        with open(self.summary_filename, "w", newline="") as f:
            fieldnames = [
                "model", "tp", "backend", "benchmark_status", "accuracy_status", "accuracy_metric",
                "failure_reason", "docker_image", "docker_cmd", "server_cmd", "client_cmd", "accuracy_cmd", "gpu_indices",
                "start_time", "end_time", "duration_sec", "port", "manual_port"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
        print(f"[SYSTEM] Summary file initialized: {self.summary_filename}")

    def log_result(self, result: BenchmarkResult):
        """Log result to memory and immediately write to CSV file"""
        with self.summary_lock:
            self.summary_log.append(result)
            # Write immediately to file
            self._append_result_to_csv(result)

    def _append_result_to_csv(self, result: BenchmarkResult):
        """Append a single result to the CSV file"""
        try:
            with open(self.summary_filename, "a", newline="") as f:
                fieldnames = [
                    "model", "tp", "backend", "benchmark_status", "accuracy_status", "accuracy_metric",
                    "failure_reason", "docker_image", "docker_cmd", "server_cmd", "client_cmd", "accuracy_cmd", "gpu_indices",
                    "start_time", "end_time", "duration_sec", "port", "manual_port"
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow({
                    "model": result.model,
                    "tp": result.tp,
                    "backend": result.backend,
                    "benchmark_status": result.benchmark_status,    
                    "accuracy_status": result.accuracy_status,
                    "accuracy_metric": result.accuracy_metric,
                    "failure_reason": result.failure_reason,                  
                    "docker_image": result.docker_image,
                    "docker_cmd": result.docker_cmd,
                    "server_cmd": result.server_cmd,
                    "client_cmd": result.client_cmd,
                    "accuracy_cmd": result.accuracy_cmd,
                    "gpu_indices": str(result.gpu_indices) if result.gpu_indices else None, 
                    "start_time": result.start_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "end_time": result.end_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "duration_sec": result.duration_sec,                    
                    "port": result.port,
                    "manual_port": result.manual_port,
                })                
            
            # Print immediate feedback with accuracy metric
            model_short = result.model.split("/")[-1][:30]
            status_emoji = "✅" if result.benchmark_status in ["success", "accuracy_only"] else "❌"
            failure_info = f" - {result.failure_reason}" if result.failure_reason else ""
            accuracy_info = f" (acc: {result.accuracy_metric:.3f})" if result.accuracy_metric is not None else ""
            print(f"[SYSTEM] Result saved: {model_short} - {status_emoji} {result.benchmark_status}{accuracy_info}{failure_info} ({result.duration_sec}s)")
            
        except Exception as e:
            print(f"[SYSTEM] Error writing result to CSV: {e}")

    def write_summary_csv(self):
        """Final summary - print terminal summary and upload to git if enabled"""
        print(f"[SYSTEM] Final summary available in {self.summary_filename}")
        self._print_terminal_summary()
        
        # Upload to Git if enabled
        if self.enable_git_upload:
            self._upload_to_git()

    def _print_terminal_summary(self):
        """Print a formatted terminal summary of all benchmark results"""
        if not self.summary_log:
            print("\n[SUMMARY] No benchmark results to display")
            return
        
        print(f"\n{'='*80}")
        print(f"BENCHMARK SUMMARY ({len(self.summary_log)} total runs)")
        print(f"{'='*80}")
        
        # Count statistics
        total_runs = len(self.summary_log)
        successful_runs = sum(1 for r in self.summary_log if r.benchmark_status == "success")
        failed_runs = sum(1 for r in self.summary_log if r.benchmark_status in ["server_failed", "client_failed"])
        accuracy_only_runs = sum(1 for r in self.summary_log if r.benchmark_status == "accuracy_only")
        
        # Accuracy statistics
        accuracy_success = sum(1 for r in self.summary_log if r.accuracy_status == "success")
        accuracy_warning = sum(1 for r in self.summary_log if r.accuracy_status == "warning")
        accuracy_failed = sum(1 for r in self.summary_log if r.accuracy_status == "failed")
        
        print(f"Status Summary:")
        print(f"   Successful benchmarks: {successful_runs}/{total_runs}")
        print(f"   Failed benchmarks: {failed_runs}/{total_runs}")
        print(f"   Accuracy-only runs: {accuracy_only_runs}/{total_runs}")
        print(f"   Accuracy success: {accuracy_success}, warning: {accuracy_warning}, failed: {accuracy_failed}")
        
        # Group by backend
        backend_stats = {}
        for result in self.summary_log:
            backend = result.backend.upper()
            if backend not in backend_stats:
                backend_stats[backend] = {"success": 0, "failed": 0, "accuracy_only": 0}
            
            if result.benchmark_status == "success":
                backend_stats[backend]["success"] += 1
            elif result.benchmark_status in ["server_failed", "client_failed"]:
                backend_stats[backend]["failed"] += 1
            elif result.benchmark_status == "accuracy_only":
                backend_stats[backend]["accuracy_only"] += 1
        
        print(f"\n Backend Summary:")
        for backend, stats in backend_stats.items():
            total_backend = sum(stats.values())
            print(f"   {backend}: {stats['success']} success, {stats['failed']} failed, {stats['accuracy_only']} accuracy-only ({total_backend} total)")
        
        # Detailed results table
        print(f"\nDetailed Results:")
        print(f"{'Model':<30} {'Backend':<8} {'Status':<15} {'Accuracy':<12} {'Duration':<10} {'Failure Reason':<30}")
        print(f"{'-'*30} {'-'*8} {'-'*15} {'-'*12} {'-'*10} {'-'*30}")
        
        for result in self.summary_log:
            model_short = result.model.split("/")[-1][:29]  # Truncate long model names
            
            # Status with emoji
            if result.benchmark_status == "success":
                status_display = "Success"
            elif result.benchmark_status == "accuracy_only":
                status_display = "Acc-Only"
            else:
                status_display = "Failed"
            
            # Accuracy display
            if result.accuracy_metric is not None:
                if result.accuracy_status == "warning":
                    acc_display = f"{result.accuracy_metric:.3f}"
                elif result.accuracy_status == "success":
                    acc_display = f"{result.accuracy_metric:.3f}"
                else:
                    acc_display = f"{result.accuracy_metric:.3f}"
            elif result.accuracy_status == "skipped":
                acc_display = "Skipped"
            else:
                acc_display = "Failed"
            
            failure_reason = (result.failure_reason or "")[:29]  # Truncate long failure reasons
            
            print(f"{model_short:<30} {result.backend.upper():<8} {status_display:<15} {acc_display:<12} {result.duration_sec:<10.1f} {failure_reason:<30}")
        
        print(f"{'='*80}")
        print(f"Full results saved to: {self.summary_filename}")
        print(f"{'='*80}")

    def _upload_to_git(self):
        """Upload benchmark results to Git repository"""
        print(f"\n[GIT] Starting Git upload process...")
        
        git_repo = "git@github.com:ROCm/aim-tech.git"
        target_branch = "main"
        target_path = "reports/benchNap/sanity_checks"
        
        # Create a temporary directory for git operations
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_dir = os.path.join(temp_dir, "aim-tech")
            
            try:
                # Clone the repository
                print(f"[GIT] Cloning repository: {git_repo}")
                clone_result = subprocess.run([
                    "git", "clone", "--depth", "1", "--branch", target_branch, git_repo, repo_dir
                ], capture_output=True, text=True, timeout=300)
                
                if clone_result.returncode != 0:
                    print(f"[GIT] Failed to clone repository:")
                    print(f"[GIT] Error: {clone_result.stderr}")
                    return False
                
                # Create target directory if it doesn't exist
                target_dir = os.path.join(repo_dir, target_path)
                os.makedirs(target_dir, exist_ok=True)
                
                # Copy the benchmark summary file
                filename = os.path.basename(self.summary_filename)
                destination_path = os.path.join(target_dir, filename)
                
                print(f"[GIT] Copying {filename} to {target_path}/")
                shutil.copy2(self.summary_filename, destination_path)
                
                # Change to repo directory for git operations
                original_cwd = os.getcwd()
                os.chdir(repo_dir)
                
                try:
                    # Configure git user (use system defaults or set generic ones)
                    git_config_result = subprocess.run([
                        "git", "config", "user.email", "benchmark-runner@rocm.com"
                    ], capture_output=True, text=True)
                    
                    subprocess.run([
                        "git", "config", "user.name", "BenchNap Runner"
                    ], capture_output=True, text=True)
                    
                    # Add the file
                    print(f"[GIT] Adding file to git index...")
                    add_result = subprocess.run([
                        "git", "add", os.path.join(target_path, filename)
                    ], capture_output=True, text=True)
                    
                    if add_result.returncode != 0:
                        print(f"[GIT] Failed to add file to git:")
                        print(f"[GIT] Error: {add_result.stderr}")
                        return False
                    
                    # Check if there are changes to commit
                    status_result = subprocess.run([
                        "git", "status", "--porcelain", os.path.join(target_path, filename)
                    ], capture_output=True, text=True)
                    
                    if not status_result.stdout.strip():
                        print(f"[GIT] No changes to commit (file may already exist with same content)")
                        return True
                    
                    # Create commit message with benchmark summary
                    commit_msg = self._generate_commit_message(filename)
                    
                    # Commit the changes
                    print(f"[GIT] Committing changes...")
                    commit_result = subprocess.run([
                        "git", "commit", "-m", commit_msg
                    ], capture_output=True, text=True)
                    
                    if commit_result.returncode != 0:
                        print(f"[GIT] Failed to commit changes:")
                        print(f"[GIT] Error: {commit_result.stderr}")
                        return False
                    
                    # Push to remote
                    print(f"[GIT] Pushing to remote repository...")
                    push_result = subprocess.run([
                        "git", "push", "origin", target_branch
                    ], capture_output=True, text=True, timeout=300)
                    
                    if push_result.returncode != 0:
                        print(f"[GIT] Failed to push changes:")
                        print(f"[GIT] Error: {push_result.stderr}")
                        return False
                    
                    print(f"[GIT] Successfully uploaded {filename} to {git_repo}")
                    print(f"[GIT] View at: https://github.com/ROCm/aim-tech/blob/main/{target_path}/{filename}")
                    return True
                    
                finally:
                    # Restore original working directory
                    os.chdir(original_cwd)
                    
            except subprocess.TimeoutExpired:
                print(f"[GIT] Git operation timed out")
                return False
            except Exception as e:
                print(f"[GIT] Unexpected error during git upload: {e}")
                return False
    
    def _generate_commit_message(self, filename: str) -> str:
        """Generate a descriptive commit message for the benchmark results"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Generate summary statistics
        total_runs = len(self.summary_log)
        successful_runs = sum(1 for r in self.summary_log if r.benchmark_status == "success")
        failed_runs = sum(1 for r in self.summary_log if r.benchmark_status in ["server_failed", "client_failed"])
        accuracy_only_runs = sum(1 for r in self.summary_log if r.benchmark_status == "accuracy_only")
        
        # Get unique backends and models
        backends = list(set(r.backend.upper() for r in self.summary_log))
        model_count = len(set(r.model for r in self.summary_log))
        
        commit_msg = f"""Add benchmark results: {filename}

Benchmark Summary ({timestamp}):
- Total runs: {total_runs}
- Successful: {successful_runs}
- Failed: {failed_runs}
- Accuracy-only: {accuracy_only_runs}
- Models tested: {model_count}
- Backends: {', '.join(backends)}

Generated by BenchNap automated benchmark runner.
"""
        return commit_msg

    def _check_ssh_key_access(self) -> bool:
        """Check if SSH key has access to the repository"""
        try:
            print(f"[GIT] Checking SSH access to repository...")
            result = subprocess.run([
                "ssh", "-T", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", "git@github.com"
            ], capture_output=True, text=True, timeout=15)
            
            # GitHub SSH returns 1 for successful auth but with no shell access
            if result.returncode == 1 and "successfully authenticated" in result.stderr:
                print(f"[GIT] SSH authentication successful")
                return True
            elif result.returncode == 255:
                print(f"[GIT] SSH authentication failed - no valid SSH key found")
                print(f"[GIT] Please add your SSH key to GitHub: https://docs.github.com/en/authentication/connecting-to-github-with-ssh")
                return False
            else:
                print(f"[GIT] SSH check returned unexpected result (code: {result.returncode})")
                print(f"[GIT] Output: {result.stderr}")
                return True  # Continue anyway, git operations will provide clearer error
                
        except subprocess.TimeoutExpired:
            print(f"[GIT] SSH connection timeout - check your network connection")
            return False
        except Exception as e:
            print(f"[GIT] Error checking SSH access: {e}")
            return False

class ServerManager:
    """Base class for server management"""
    
    def __init__(self):
        self.cmd_line = ""
        self.failure_reason = None  # Track failure reason

    def setup_environment(self, config: Dict[str, Any], gpu_indices: Optional[List[int]] = None) -> Dict[str, str]:
        """Setup environment variables for server"""
        env = os.environ.copy()
        
        if gpu_indices:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_indices)
        
        if "env" in config:
            for key, value in config["env"].items():
                env[key] = str(value)
        
        return env

    def _wait_for_readiness(self, proc: subprocess.Popen, config: Dict[str, Any], 
                          model_tag: str, ready_message: str) -> Optional[subprocess.Popen]:
        """Wait for server to be ready"""
        q = queue.Queue()
        t = threading.Thread(
            target=OutputStreamer.stream_output, 
            args=(proc, q, f"{model_tag}-SERVER"), 
            daemon=True
        )
        t.start()

        timeout_sec = 2000 if config.get("tp", 0) >= 8 else 2000
        start_time = time.time()
        last_lines = []  # Capture last few lines for failure analysis
        server_ready = False  # Track if server became ready

        try:
            while time.time() - start_time < timeout_sec:
                # Check if process has exited unexpectedly
                if proc.poll() is not None:
                    self.failure_reason = f"Server process exited with code {proc.returncode}. Last output: {' '.join(last_lines[-2:])}"
                    print(f"[{model_tag}-SERVER] Process exited with return code {proc.returncode}.")
                    return None

                try:
                    line = q.get(timeout=1)
                    last_lines.append(line.strip())
                    if len(last_lines) > 5:  # Keep only last 5 lines
                        last_lines.pop(0)
                        
                    if ready_message in line:
                        print(f"[{model_tag}-SERVER] Server ready!")
                        server_ready = True  # Mark server as ready
                        return proc
                except queue.Empty:
                    continue

            # Timeout reached - server failed to start within time limit
            self.failure_reason = f"Server startup timeout after {timeout_sec}s. Last output: {' '.join(last_lines[-2:])}"
            print(f"[{model_tag}-SERVER] Timeout waiting for readiness after {timeout_sec}s.")
            
        except Exception as e:
            # Handle any unexpected errors during waiting
            self.failure_reason = f"Error while waiting for server readiness: {str(e)}"
            print(f"[{model_tag}-SERVER] Error waiting for readiness: {e}")
        
        finally:
            # Only terminate server if it didn't become ready successfully
            if not server_ready and proc.poll() is None:  # Process is still running and not ready
                print(f"[{model_tag}-SERVER] Terminating unready server process...")
                try:
                    ProcessManager.safe_terminate(proc, model_tag)
                    print(f"[{model_tag}-SERVER] Server process terminated successfully.")
                except Exception as termination_error:
                    print(f"[{model_tag}-SERVER] Error during server termination: {termination_error}")
                    # Force kill as last resort
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                        print(f"[{model_tag}-SERVER] Server process force killed.")
                    except Exception as kill_error:
                        print(f"[{model_tag}-SERVER] Failed to force kill server: {kill_error}")
        
        return None


class VLLMServer(ServerManager):
    """Handles VLLM server operations"""
    
    def build_command(self, config: Dict[str, Any], port: Optional[int] = None) -> List[str]:
        """Build VLLM server command based on config"""
        if config.get("profile") == 1:
            cmd = [
                "python3", "-m", "vllm.entrypoints.openai.api_server",
                "--model", config["model"],
                "--tensor-parallel-size", str(config["tp"]),        
                "--trust-remote-code",    
                #"--collect-detailed-traces", 
            ]
        else:
            cmd = [
                "vllm", "serve",
                "-tp", str(config["tp"]),                
                config["model"],
                "--trust-remote-code",
            ]
        
        if port:
            cmd.extend(["--port", str(port)])
        
        if config.get("extra_args", "").strip():
            cmd.extend(config["extra_args"].split())

        if config.get("compilation_config") == 1:
            cmd.extend(["--compilation-config", '{"full_cuda_graph": true}'])

        if config.get("compilation_config") == 2:
            cmd.extend(["--compilation-config", '{"cudagraph_mode": "FULL_AND_PIECEWISE"}'])
            #cmd.extend(["--compilation-config", '{"cudagraph_mode": "FULL"}'])
            #cmd.extend(["--compilation-config", '{"cudagraph_mode": "PIECEWISE"}'])

        return cmd

    def setup_environment(self, config: Dict[str, Any], gpu_indices: Optional[List[int]] = None) -> Dict[str, str]:
        """Setup environment variables for VLLM server"""
        env = super().setup_environment(config, gpu_indices)
        
        if config.get("profile") == 1:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            model_tag = config["model"].split("/")[-1].strip()
            backend = config.get("backend", "").lower()
            profile_path = f"./results_profile/{backend.upper()}_{model_tag}_{timestamp}"
            os.makedirs(profile_path, exist_ok=True)
            env["VLLM_TORCH_PROFILER_DIR"] = profile_path
            #env["VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY"] = "1"
            #env["VLLM_TORCH_PROFILER_WITH_STACK"] = "1"
            #env["VLLM_TORCH_PROFILER_WITH_FLOPS"] = "1"
        
        return env

    def launch_and_wait(self, config: Dict[str, Any], port: Optional[int] = None, 
                       gpu_indices: Optional[List[int]] = None) -> Optional[subprocess.Popen]:
        """Launch VLLM server and wait for readiness"""
        cmd = self.build_command(config, port)
        env = self.setup_environment(config, gpu_indices)        
        model_tag = config["model"].split("/")[-1].strip()
        
        # Build environment variables string for command line display
        env_vars = []
        for key, value in env.items():
            if key not in os.environ or os.environ[key] != value:
                env_vars.append(f"{key}={value}")
        
        # Store the complete command line including environment variables
        cmd_str = " ".join(cmd)
        self.cmd_line = " ".join(env_vars + [cmd_str]) if env_vars else cmd_str
        
        # Print launch information
        gpu_info = f" on GPUs {gpu_indices}" if gpu_indices else ""
        port_info = f" port {port}" if port else ""
        print(f"[{model_tag}-SERVER] Launching vLLM{gpu_info}{port_info}: {cmd_str}")
        
        if "env" in config and config["env"]:
            print(f"[{model_tag}-SERVER] Environment variables:")
            for key, value in config["env"].items():
                print(f"[{model_tag}-SERVER]   {key}={value}")      
        
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=os.setsid,
            env=env
        )
        
        return self._wait_for_readiness(proc, config, model_tag, SERVER_READY_MESSAGES["vllm"])


class SGLangServer(ServerManager):
    """Handles SGLang server operations"""
    
    def build_command(self, config: Dict[str, Any], port: Optional[int] = None) -> List[str]:
        """Build SGLang server command based on config"""
        cmd = [
            "python3", "-m", "sglang.launch_server",
            "--model-path", config["model"],
            "--tp", str(config["tp"]),
        ]
        
        if port:
            cmd.extend(["--port", str(port)])
        
        if config.get("extra_args", "").strip():
            cmd.extend(config["extra_args"].split())

        return cmd

    def setup_environment(self, config: Dict[str, Any], gpu_indices: Optional[List[int]] = None) -> Dict[str, str]:
        """Setup environment variables for SGLang server"""
        env = super().setup_environment(config, gpu_indices)
        
        if config.get("profile") == 1:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            model_tag = config["model"].split("/")[-1].strip()
            backend = config.get("backend", "").lower()
            profile_path = f"./results_profile/{backend.upper()}_{model_tag}_{timestamp}"
            os.makedirs(profile_path, exist_ok=True)
            env["SGLANG_TORCH_PROFILER_DIR"] = profile_path            
        
        return env

    def launch_and_wait(self, config: Dict[str, Any], port: Optional[int] = None, 
                       gpu_indices: Optional[List[int]] = None) -> Optional[subprocess.Popen]:
        """Launch SGLang server and wait for readiness"""
        cmd = self.build_command(config, port)
        env = self.setup_environment(config, gpu_indices)
        
        model_tag = config["model"].split("/")[-1].strip()
        
        # Build environment variables string for command line display
        env_vars = []
        for key, value in env.items():
            if key not in os.environ or os.environ[key] != value:
                env_vars.append(f"{key}={value}")
        
        # Store the complete command line including environment variables
        cmd_str = " ".join(cmd)
        self.cmd_line = " ".join(env_vars + [cmd_str]) if env_vars else cmd_str
        
        # Print launch information
        gpu_info = f" on GPUs {gpu_indices}" if gpu_indices else ""
        port_info = f" port {port}" if port else ""
        print(f"[{model_tag}-SERVER] Launching SGLang{gpu_info}{port_info}: {cmd_str}")
        
        if "env" in config and config["env"]:
            print(f"[{model_tag}-SERVER] Environment variables:")
            for key, value in config["env"].items():
                print(f"[{model_tag}-SERVER]   {key}={value}")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            preexec_fn=os.setsid,
            env=env
        )

        return self._wait_for_readiness(proc, config, model_tag, SERVER_READY_MESSAGES["sglang"])


class Client:
    """Handles client operations for both backends"""
    
    def __init__(self, test_run: bool = False):
        self.test_run = test_run
        self.failure_reason = None  # Track failure reason
        self.docker_image = None  # Store the docker image instead of client command
        self.launch_command: Optional[str] = None  # Invocation command for client.py
        self.cmd_line: Optional[str] = None  # Benchmark command(s) executed by the client
        self._executed_commands: List[str] = []

    def _reset_state(self):
        """Reset per-run tracking fields."""
        self.failure_reason = None
        self.launch_command = None
        self.cmd_line = None
        self._executed_commands = []

    def _record_benchmark_command(self, line: str):
        """Capture the actual benchmark command emitted by client.py."""
        stripped = line.strip()
        if stripped.startswith("Command:"):
            cmd_text = stripped.split("Command:", 1)[1].strip()
            if cmd_text:
                self._executed_commands.append(cmd_text)

    def _finalize_command_log(self):
        """Finalize tracked benchmark commands into a single string."""
        if self._executed_commands:
            self.cmd_line = " | ".join(self._executed_commands)

    def _build_launch_command(self, config: Dict[str, Any], server_cmd: str, port: int, docker_image: str) -> List[str]:
        client_script = str(SCRIPT_DIR / "client.py")
        backend = config.get("backend", "vllm").lower()

        cmd = [
            "python3", client_script,
            "--test_version", backend,
            "--port", str(port),
            "--model", config["model"],
            "--server_cmd", server_cmd,
            "--docker-image", docker_image,
            "--tp", str(config["tp"]),
            "--config-path", args.config,
        ]

        if config.get("profile") == 1:
            cmd.append("--profile")

        if self.test_run:
            cmd.append("--test_run")

        return cmd

    def plan_launch_command(self, config: Dict[str, Any], server_cmd: str, port: int, 
                             docker_image: Optional[str] = None, reset_state: bool = False) -> List[str]:
        """Plan the client launch command without executing it."""
        if reset_state:
            self._reset_state()

        metadata = load_docker_metadata()
        effective_image = docker_image or metadata.get("image") or "unknown"
        self.docker_image = effective_image

        cmd = self._build_launch_command(config, server_cmd, port, effective_image)
        self.launch_command = shlex.join(cmd)
        return cmd

    def run_benchmark(self, config: Dict[str, Any], server_cmd: str, port: int = 8000, 
                      docker_image: Optional[str] = None) -> bool:
        """Run client benchmark"""
        model_tag = config["model"].split("/")[-1].strip()
        backend = config.get("backend", "vllm").lower()

        cmd = self.plan_launch_command(
            config,
            server_cmd,
            port,
            docker_image=docker_image,
            reset_state=True
        )

        print(f"[{model_tag}-CLIENT] Running {backend.upper()} benchmark: {self.launch_command}")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        output_lines = []
        for line in proc.stdout:
            print(f"[{model_tag}-CLIENT] {line}", end="")
            output_lines.append(line.strip())
            self._record_benchmark_command(line)
            if CLIENT_DONE_MESSAGE in line:
                print(f"[{model_tag}-CLIENT] Benchmark complete!")
                proc.wait()
                self._finalize_command_log()
                if not self.cmd_line:
                    self.cmd_line = self.launch_command
                return True

        proc.wait()
        self._finalize_command_log()
        
        # Capture failure reason from output
        if proc.returncode != 0:
            error_info = ' '.join(output_lines[-3:]) if output_lines else "Unknown error"
            self.failure_reason = f"Client failed with code {proc.returncode}: {error_info}"
        else:
            self.failure_reason = "Client completed but benchmark completion message not found"
            
        if not self.cmd_line:
            self.cmd_line = self.launch_command

        return False

class ModelChecker:
    """Handles model availability checking and downloading"""
    
    def __init__(self):
        """
        Initialize ModelChecker      
        """
        self.cache_dir = "/hf_cache"    
    
    def _is_hf_repo_format(self, model_path: str) -> bool:
        """Check if model path is in HuggingFace repository format (org/model or model)"""
        # Local paths typically contain / or \ or start with . or ~
        if (model_path.startswith('.') or 
            model_path.startswith('~') or
            model_path.startswith('/')): 
            return False
        
        # HF format: either "model" or "org/model"
        parts = model_path.split('/')
        return len(parts) <= 2 and all(part.strip() for part in parts)
    
    def _get_hf_model_cache_path(self, repo_id: str) -> str:
        """Get expected cache path for HuggingFace model"""
        # Convert repo_id to cache directory format
        # Example: "Qwen/Qwen2.5-7B-Instruct" -> "models--Qwen--Qwen2.5-7B-Instruct"
        cache_name = "models--" + repo_id.replace("/", "--")
        return os.path.join(self.cache_dir, cache_name)
    
    def _check_hf_model_downloaded(self, repo_id: str) -> bool:
        """Check if HuggingFace model is already downloaded"""
        cache_path = self._get_hf_model_cache_path(repo_id)
        
        if not os.path.exists(cache_path):
            return False
        
        # Check for essential model files
        essential_files = ["config.json"]
        snapshots_dir = os.path.join(cache_path, "snapshots")
        
        if not os.path.exists(snapshots_dir):
            return False
        
        # Find the latest snapshot directory
        try:
            snapshot_dirs = [d for d in os.listdir(snapshots_dir) 
                           if os.path.isdir(os.path.join(snapshots_dir, d))]
            if not snapshot_dirs:
                return False
            
            # Use the most recent snapshot
            latest_snapshot = max(snapshot_dirs, 
                                key=lambda d: os.path.getmtime(os.path.join(snapshots_dir, d)))
            snapshot_path = os.path.join(snapshots_dir, latest_snapshot)
            
            # Check if essential files exist
            for file in essential_files:
                if not os.path.exists(os.path.join(snapshot_path, file)):
                    return False
            
            return True
            
        except Exception as e:
            print(f"[MODEL-CHECK] Error checking model cache for {repo_id}: {e}")
            return False
    
    def _download_hf_model(self, repo_id: str, model_tag: str) -> bool:
        """Download HuggingFace model using huggingface-hub"""
        try:
            print(f"[{model_tag}] Downloading model from HuggingFace: {repo_id}")
            
            # Try to import huggingface_hub
            try:
                from huggingface_hub import snapshot_download
            except ImportError:
                print(f"[{model_tag}] huggingface_hub not installed. Install with: pip install huggingface_hub")
                return False
            
            # Download the model
            print(f"[{model_tag}] Starting download to {self.cache_dir}...")
            downloaded_path = snapshot_download(
                repo_id=repo_id,
                allow_patterns=["*.safetensors"],
                cache_dir=self.cache_dir,
                ignore_patterns=["*.git*", "README.md", "*.md"],  # Skip unnecessary files
                local_files_only=False
            )
            
            print(f"[{model_tag}] Successfully downloaded to: {downloaded_path}")
            return True
            
        except Exception as e:
            print(f"[{model_tag}] Failed to download model {repo_id}: {e}")
            return False
    
    def _check_local_model_exists(self, model_path: str) -> bool:
        """Check if local model directory exists and contains model files"""
        # Expand user path
        expanded_path = os.path.expanduser(model_path)
        
        if not os.path.exists(expanded_path):
            return False
        
        if not os.path.isdir(expanded_path):
            return False
        
        # Check for essential model files
        essential_files = ["config.json"]
        for file in essential_files:
            if not os.path.exists(os.path.join(expanded_path, file)):
                return False
        
        return True
    
    def check_model_availability(self, model_path: str, auto_download: bool = True) -> bool:
        """
        Check if model is available and download if necessary
        
        Args:
            model_path: Model path (HF repo ID or local path)
            auto_download: Whether to automatically download missing HF models
            
        Returns:
            bool: True if model is available, False otherwise
        """
        model_tag = model_path.split("/")[-1] if "/" in model_path else model_path
        
        if self._is_hf_repo_format(model_path):
            print(f"[{model_tag}] Checking HuggingFace model: {model_path}")
            
            # Check if already downloaded
            if self._check_hf_model_downloaded(model_path):
                cache_path = self._get_hf_model_cache_path(model_path)
                print(f"[{model_tag}] Model found in cache: {cache_path}")
                return True
            else:
                print(f"[{model_tag}] Model not found in cache")
                
                if auto_download:
                    return self._download_hf_model(model_path, model_tag)
                else:
                    print(f"[{model_tag}] Auto-download disabled")
                    return False
        else:
            print(f"[{model_tag}] Checking local model path: {model_path}")
            
            if self._check_local_model_exists(model_path):
                print(f"[{model_tag}] Local model found: {os.path.expanduser(model_path)}")
                return True
            else:
                print(f"[{model_tag}] Local model not found: {os.path.expanduser(model_path)}")
                return False
    
    def check_all_models(self, model_configs: List[Dict[str, Any]], auto_download: bool = True) -> Dict[str, bool]:
        """
        Check availability of all models in configurations
        
        Args:
            model_configs: List of model configurations
            auto_download: Whether to automatically download missing HF models
            
        Returns:
            Dict mapping model paths to availability status
        """
        print(f"[MODEL-CHECK] Checking availability of {len(model_configs)} models...")        
        print(f"[MODEL-CHECK] Auto-download: {auto_download}")
        
        results = {}
        failed_models = []
        
        for i, config in enumerate(model_configs, 1):
            model_path = config["model"]
            print(f"\n[MODEL-CHECK] ({i}/{len(model_configs)}) Checking: {model_path}")
            
            is_available = self.check_model_availability(model_path, auto_download)
            results[model_path] = is_available
            
            if not is_available:
                failed_models.append(model_path)
        
        print(f"\n[MODEL-CHECK] Summary:")
        print(f"[MODEL-CHECK] Available: {len(results) - len(failed_models)}/{len(results)}")
        print(f"[MODEL-CHECK] Unavailable: {len(failed_models)}/{len(results)}")
        
        if failed_models:
            print(f"[MODEL-CHECK] Failed models:")
            for model in failed_models:
                print(f"[MODEL-CHECK]   - {model}")
            return results
        
        print(f"[MODEL-CHECK] All models are available!")
        return results


class BenchmarkRunner:
    """Main benchmark runner class supporting multiple backends"""
    
    def __init__(self, model_configs: List[Dict[str, Any]], parallel: bool = False, test_run: bool = False, manual_ports: bool = False, enable_git_upload: bool = False):
        self.model_configs = model_configs
        self.parallel = parallel
        self.test_run = test_run
        self.manual_ports = manual_ports
        self.enable_git_upload = enable_git_upload
        self.gpu_count = torch.cuda.device_count() or 1
        
        # Components
        self.results_manager = ResultsManager(enable_git_upload=enable_git_upload)
        self.vllm_server = VLLMServer()
        self.sglang_server = SGLangServer()
        self.client = Client(test_run)
        self.accuracy_evaluator = AccuracyEvaluator(test_run)
        
        # Validate configurations
        self._validate_configs()
        
        if self.manual_ports:
            self._validate_manual_ports()

    def _validate_configs(self):
        """Validate model configurations"""
        for config in self.model_configs:
            backend = config.get("backend", "vllm").lower()
            if backend not in ["vllm", "sglang"]:
                raise ValueError(f"Unsupported backend '{backend}'. Supported backends: vllm, sglang")

    def _validate_manual_ports(self):
        """Validate manual port configurations"""
        used_ports = set()
        
        for config in self.model_configs:
            if "port" not in config:
                raise ValueError(f"Manual port allocation enabled but model '{config['model']}' has no 'port' specified in config")
            
            port = config["port"]
            if not isinstance(port, int) or port < 1024 or port > 65535:
                raise ValueError(f"Invalid port {port} for model '{config['model']}'. Must be integer between 1024-65535")
            
            if port in used_ports:
                raise ValueError(f"Duplicate port {port} found in configurations")
            
            used_ports.add(port)
        
        print(f"[SYSTEM] Manual port validation passed. Using ports: {sorted(used_ports)}")

    def _get_port_for_config(self, config: Dict[str, Any], default_port: int = 8000) -> int:
        """Get port for a specific config - manual or auto-assigned"""
        if self.manual_ports:
            return config["port"]
        return default_port

    def _get_server_for_backend(self, backend: str) -> ServerManager:
        """Get appropriate server manager for backend - create fresh instance for thread safety"""
        backend = backend.lower()
        if backend == "vllm":
            return VLLMServer()  # Create fresh instance
        elif backend == "sglang":
            return SGLangServer()  # Create fresh instance
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def run_single_benchmark(self, config: Dict[str, Any], port: int = 8000, 
                           gpu_indices: Optional[List[int]] = None) -> BenchmarkResult:
        """Run a single benchmark (used by both serial and parallel)"""
        # Create fresh instances for each benchmark to avoid cross-contamination in parallel mode
        client = Client(self.test_run)
        accuracy_evaluator = AccuracyEvaluator(self.test_run)
        
        model_tag = config["model"].split("/")[-1].strip()
        backend = config.get("backend", "vllm").lower()
        start_time = datetime.now()
        
        # Use manual port if specified
        actual_port = self._get_port_for_config(config, port)
        manual_port_flag = actual_port != port if not self.manual_ports else True

        docker_metadata = load_docker_metadata()
        docker_image = docker_metadata.get("image", "unknown")
        docker_cmd = docker_metadata.get("docker_cmd")
        
        # Check if this is accuracy-only mode
        if config.get("accuracy") == 2:
            print(f"\n[{model_tag}] Starting Accuracy-Only Evaluation with {backend.upper()}")
            if gpu_indices:
                print(f"[{model_tag}] Assigned GPUs: {gpu_indices}")
            
            # Get appropriate server for accuracy-only mode (create fresh instance)
            server = self._get_server_for_backend(backend)
            
            # Launch server for accuracy evaluation
            server_proc = server.launch_and_wait(config, actual_port, gpu_indices)
            if server_proc is None:
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()
                accuracy_evaluator.build_accuracy_command(config, actual_port)
                server_cmd_value = server.cmd_line
                client_cmd_value = client.cmd_line or client.launch_command
                return BenchmarkResult(
                    model=config["model"],
                    tp=config["tp"],
                    backend=backend,
                    benchmark_status="server_failed",
                    start_time=start_time,
                    end_time=end_time,
                    duration_sec=round(duration, 2),
                    port=actual_port,
                    gpu_indices=gpu_indices,
                    manual_port=actual_port if self.manual_ports else None,
                    accuracy_status="failed",
                    accuracy_metric=None,
                    failure_reason=server.failure_reason,
                    docker_image=docker_image,
                    server_cmd=server_cmd_value,
                    docker_cmd=docker_cmd,
                    client_cmd=client_cmd_value,
                    accuracy_cmd=accuracy_evaluator.accuracy_cmd
                )
            
            print(f"[{model_tag}-ACCURACY] Server running on port {actual_port}, starting accuracy evaluation...")
            
            # Run accuracy evaluation using the running server
            accuracy_success = accuracy_evaluator.run_accuracy_eval(config, actual_port, gpu_indices)
            accuracy_metric = accuracy_evaluator.accuracy_metric if accuracy_success else None
            accuracy_cmd = accuracy_evaluator.accuracy_cmd
            
            # Cleanup server after accuracy evaluation
            ProcessManager.safe_terminate(server_proc, model_tag)
            
            # Determine accuracy status with warning threshold
            if accuracy_success:
                if accuracy_metric is not None and accuracy_metric < 0.8:
                    accuracy_status = "warning"
                else:
                    accuracy_status = "success"
            else:
                accuracy_status = "failed"
            
            failure_reason = None if accuracy_success else accuracy_evaluator.failure_reason
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            server_cmd_value = server.cmd_line
            client_cmd_value = client.cmd_line or client.launch_command
            
            # Update result display for warning status
            if accuracy_status == "warning":
                result_emoji = "WARNING"
            else:
                result_emoji = "SUCCESS" if accuracy_success else "FAILED"
            
            metric_info = f" (exact_match: {accuracy_metric:.3f})" if accuracy_metric is not None else ""
            print(f"[{model_tag}] Accuracy-Only {result_emoji}{metric_info}")
            
            return BenchmarkResult(
                model=config["model"],
                tp=config["tp"],
                backend=backend,
                benchmark_status="accuracy_only",
                start_time=start_time,
                end_time=end_time,
                duration_sec=round(duration, 2),
                port=actual_port,
                gpu_indices=gpu_indices,
                manual_port=actual_port if self.manual_ports else None,
                accuracy_status=accuracy_status,
                accuracy_metric=accuracy_metric,
                failure_reason=failure_reason,
                docker_image=docker_image,
                server_cmd=server_cmd_value,
                docker_cmd=docker_cmd,
                client_cmd=client_cmd_value,
                accuracy_cmd=accuracy_cmd
            )
        
        # Regular benchmark mode
        print(f"\n[{model_tag}] Starting {backend.upper()} Benchmark")
        if gpu_indices:
            print(f"[{model_tag}] Assigned GPUs: {gpu_indices}")
        print(f"[{model_tag}] Port: {actual_port}" + (" (manual)" if manual_port_flag and self.manual_ports else ""))

        # Get appropriate server (create fresh instance)
        server = self._get_server_for_backend(backend)
        
        # Launch server
        server_proc = server.launch_and_wait(config, actual_port, gpu_indices)
        if server_proc is None:
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            client.plan_launch_command(
                config,
                server.cmd_line or "",
                actual_port,
                docker_image=docker_image,
                reset_state=True
            )
            if config.get("accuracy"):
                accuracy_evaluator.build_accuracy_command(config, actual_port)
            server_cmd_value = server.cmd_line
            client_command_for_result = client.cmd_line or client.launch_command
            return BenchmarkResult(
                model=config["model"],
                tp=config["tp"],
                backend=backend,
                benchmark_status="server_failed",
                start_time=start_time,
                end_time=end_time,
                duration_sec=round(duration, 2),
                port=actual_port,
                gpu_indices=gpu_indices,
                manual_port=actual_port if self.manual_ports else None,
                accuracy_status="skipped",
                accuracy_metric=None,
                failure_reason=server.failure_reason,
                docker_image=docker_image,
                server_cmd=server_cmd_value,
                docker_cmd=docker_cmd,
                client_cmd=client_command_for_result,
                accuracy_cmd=accuracy_evaluator.accuracy_cmd
            )

        # Run client
        success = client.run_benchmark(config, server.cmd_line, actual_port, docker_image=docker_image)
        
        # Run accuracy evaluation BEFORE server cleanup if enabled (accuracy=1)
        accuracy_status = "skipped"
        accuracy_failure_reason = None
        accuracy_metric = None
        accuracy_cmd = None
        if config.get("accuracy") == 1:
            print(f"[{model_tag}] Running accuracy evaluation using existing server on port {actual_port}...")
            accuracy_success = accuracy_evaluator.run_accuracy_eval(config, actual_port, gpu_indices)
            accuracy_metric = accuracy_evaluator.accuracy_metric if accuracy_success else None
            accuracy_cmd = accuracy_evaluator.accuracy_cmd
            
            # Determine accuracy status with warning threshold
            if accuracy_success:
                if accuracy_metric is not None and accuracy_metric < 0.8:
                    accuracy_status = "warning"
                else:
                    accuracy_status = "success"
            else:
                accuracy_status = "failed"
                accuracy_failure_reason = accuracy_evaluator.failure_reason
        
        # Cleanup server after accuracy evaluation (if any)
        ProcessManager.safe_terminate(server_proc, model_tag)
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        benchmark_status = "success" if success else "client_failed"
        
        # Determine overall failure reason
        failure_reason = None
        if not success:
            failure_reason = client.failure_reason
        elif accuracy_status == "failed":
            failure_reason = f"Benchmark passed but accuracy failed: {accuracy_failure_reason}"
        elif accuracy_status == "warning":
            failure_reason = f"Benchmark passed but accuracy below threshold: {accuracy_metric:.3f} < 0.8"
        
        result_emoji = "SUCCESS" if success else "FAILED"
        accuracy_emoji = ""
        if config.get("accuracy") == 1:
            if accuracy_status == "success" and accuracy_metric is not None:
                accuracy_emoji = f" ({accuracy_metric:.3f})"
            elif accuracy_status == "warning" and accuracy_metric is not None:
                accuracy_emoji = f" ({accuracy_metric:.3f})"
            else:
                accuracy_emoji = " (accuracy failed)"
        
        print(f"[{model_tag}] {backend.upper()} Benchmark {result_emoji}{accuracy_emoji}")

        server_cmd_value = server.cmd_line
        client_command_for_result = client.cmd_line or client.launch_command

        return BenchmarkResult(
            model=config["model"],
            tp=config["tp"],
            backend=backend,
            benchmark_status=benchmark_status,
            start_time=start_time,
            end_time=end_time,
            duration_sec=round(duration, 2),
            port=actual_port,
            gpu_indices=gpu_indices,
            manual_port=actual_port if self.manual_ports else None,
            accuracy_status=accuracy_status,
            accuracy_metric=accuracy_metric,
            failure_reason=failure_reason,
            docker_image=client.docker_image or docker_image,
            server_cmd=server_cmd_value,
            docker_cmd=docker_cmd,
            client_cmd=client_command_for_result,
            accuracy_cmd=accuracy_cmd
        )

    def run_all_serial(self):
        """Run all benchmarks serially"""
        print("Running benchmarks in SERIAL mode")
        
        for config in self.model_configs:
            ProcessManager.kill_previous_run()
            time.sleep(10)
            
            # For serial mode, use manual port if specified, otherwise use BASE_PORT
            port = self._get_port_for_config(config, BASE_PORT)
            result = self.run_single_benchmark(config, port)
            self.results_manager.log_result(result)
            time.sleep(10)

    def run_all_parallel(self):
        """Run all benchmarks in parallel"""
        print(f"Running benchmarks in PARALLEL mode (GPUs: {self.gpu_count})")
        
        ProcessManager.kill_previous_run()
        time.sleep(10)

        available_gpus = list(range(self.gpu_count))
        pending_configs = list(enumerate(self.model_configs))
        futures = {}

        with ThreadPoolExecutor(max_workers=len(self.model_configs)) as executor:
            while pending_configs or futures:
                # Start new benchmarks if resources available
                for idx, config in pending_configs.copy():
                    tp = config.get("tp", 1)
                    if len(available_gpus) >= tp:
                        gpu_indices = available_gpus[:tp]
                        available_gpus = available_gpus[tp:]
                        
                        # Use manual port if specified, otherwise auto-assign
                        port = self._get_port_for_config(config, BASE_PORT + idx)
                        
                        future = executor.submit(
                            self.run_single_benchmark, 
                            config, 
                            port, 
                            gpu_indices
                        )
                        futures[future] = gpu_indices
                        pending_configs.remove((idx, config))

                # Wait for at least one to complete
                if not futures:
                    time.sleep(1)
                    continue

                done, _ = wait(futures.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    result = fut.result()
                    self.results_manager.log_result(result)
                    available_gpus.extend(futures.pop(fut))

    def run_all(self):
        """Main entry point to run all benchmarks"""
        backends = list(set(config.get("backend", "vllm").lower() for config in self.model_configs))
        
        print(f"Starting Multi-Backend Benchmark Runner")
        print(f"Backends: {', '.join(b.upper() for b in backends)}")
        print(f"Total configs: {len(self.model_configs)}")
        print(f"Available GPUs: {self.gpu_count}")
        print(f"Test run: {self.test_run}")
        print(f"Manual ports: {self.manual_ports}")
        print(f"Git upload: {self.enable_git_upload}")
        
        # Check SSH access if git upload is enabled
        if self.enable_git_upload:
            if not self.results_manager._check_ssh_key_access():
                print(f"[GIT] SSH access check failed. Git upload will be attempted but may fail.")
                print(f"[GIT] Ensure you have SSH keys set up for GitHub access.")
        
        time.sleep(5)
        # Check if any config has accuracy evaluation enabled
        has_accuracy = any(config.get("accuracy", 0) > 0 for config in self.model_configs)
        if has_accuracy:
            # Attempt to auto-install lm_eval[api] if not present
            if not self.test_run and not self.accuracy_evaluator.check_lm_eval_installation():
                print(f"[SYSTEM] lm_eval not found, attempting to auto-install lm_eval[api] ...")
                try:
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "lm_eval[api]"])
                    print(f"[SYSTEM] lm_eval[api] installed successfully.")
                except Exception as e:
                    print(f"[SYSTEM] Failed to auto-install lm_eval[api]: {e}")
                    print(f"[SYSTEM] Please install manually: pip install lm_eval[api]")
                    print(f"[SYSTEM] Stopping execution")
                    return            
        
        if self.parallel:
            self.run_all_parallel()
        else:
            self.run_all_serial()
        
        self.results_manager.write_summary_csv()
        print("All benchmarks completed!")


def parse_args():
    parser = argparse.ArgumentParser(description="Run multi-backend benchmarks with configurable model configs")
    parser.add_argument(
        "--config", 
        type=str, 
        required=True,
        help="Path to the YAML configuration file (required)"
    )
    parser.add_argument(
        "--test-run",
        action="store_true",
        help="Test run for debugging purposes, will not run the full benchmark."
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Enable parallel GPU benchmarking (one model per GPU group)."
    )
    parser.add_argument(
        "--manual-ports",
        action="store_true",
        help="Enable manual port allocation. Each model config must specify a 'port' field."
    )
    parser.add_argument(
        "--git",
        action="store_true",
        help="Automatically upload benchmark results to GitHub repository (https://github.com/ROCm/aim-tech/tree/main/benchmarks)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    with open(args.config, "r") as f:
        yaml_data = yaml.safe_load(f)
        MODEL_CONFIGS = yaml_data["model_configs"]

    # Check model availability
    model_checker = ModelChecker()
    model_availability = model_checker.check_all_models(MODEL_CONFIGS, auto_download=True)

    # Filter out unavailable models
    unavailable_models = [model for model, available in model_availability.items() if not available]
    if unavailable_models:
        print("\n[SYSTEM] The following models are unavailable and will be skipped:")
        for model in unavailable_models:
            print(f"[SYSTEM]   - {model}")
        
    runner = BenchmarkRunner(
        MODEL_CONFIGS, 
        parallel=args.parallel, 
        test_run=args.test_run, 
        manual_ports=args.manual_ports,
        enable_git_upload=args.git  # Pass the git flag
    )
    runner.run_all()

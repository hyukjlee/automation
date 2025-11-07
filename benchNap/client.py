import os
import argparse
import json
import csv
from datetime import datetime
import time
import yaml
from typing import List, Dict, Tuple, Any


class BenchmarkConfig:
    """Configuration class to hold benchmark parameters."""
    
    def __init__(self, config_path: str = "./configs/configs_example.yaml"):
        self.config_path = config_path
        self.random_range_ratio = 0.0  # Default until config overrides
        self.load_config()
    
    def load_config(self):
        """Load configuration from YAML file."""
        with open(self.config_path, "r") as f:
            temp = yaml.safe_load(f)
            
            # Find the first config that has client settings
            client_config = None
            for config in temp['model_configs']:
                if 'client' in config:
                    client_config = config['client']
                    break
            
            if client_config is None:
                # Fallback to default values if no client config found
                raise RuntimeError("No client configuration found in config file")                
            else:
                # Parse isl_osl - handle both formats
                if 'isl_osl' in client_config:
                    isl_osl_raw = client_config['isl_osl']
                    if isinstance(isl_osl_raw, list) and len(isl_osl_raw) > 0:
                        # Check if it's already in the correct format [[isl, osl], [isl, osl]]
                        if isinstance(isl_osl_raw[0], list):
                            self.isl_osl = isl_osl_raw
                        else:
                            # Handle single pair format [isl, osl] -> [[isl, osl]]
                            self.isl_osl = [isl_osl_raw]
                    else:
                        raise RuntimeError("Wrong format for isl_osl in config file") 
                else:
                    raise RuntimeError("Wrong format for isl_osl in config file") 
                
                # Parse max_concurrency
                if 'max_concurrency' in client_config:
                    max_conc_raw = client_config['max_concurrency']
                    if isinstance(max_conc_raw, list):
                        self.max_concurrency = max_conc_raw
                    else:
                        # Handle single value -> [value]
                        self.max_concurrency = [max_conc_raw]
                else:
                    self.max_concurrency = [1, 4, 8]  # Default fallback

                if 'random_range_ratio' in client_config:
                    self.random_range_ratio = client_config['random_range_ratio']

            print(f"Loaded client config - ISL/OSL pairs: {self.isl_osl}, Max concurrency: {self.max_concurrency}")

class BenchmarkRunner:
    """Main class for running multi-backend benchmarks."""
    
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.config = BenchmarkConfig(args.config_path)
        self.command_map = {}
        self.file_idx = 0
        self.backend = args.test_version.lower()
        self.random_range_ratio = getattr(self.config, "random_range_ratio", 1)
        self.setup_directories()
        self.setup_parameters()
        self.failure_reason = None  # Track failure reasons
    
    def setup_directories(self):
        """Create necessary directories for results."""
        test_version = self.args.test_version.upper()
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = self.args.model.replace("/", "_")
        
        self.results_dir = f'./results_log/{test_version}_{model_name}_logs_{current_time}/'
        self.results_csv_dir = f'./results_csv/'
        
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.results_csv_dir, exist_ok=True)
        
        # Setup CSV paths
        csv_filename = f"{test_version}_{model_name}_{current_time}_results.csv"
        self.csv_result_path = os.path.join(self.results_dir, csv_filename)
        self.log_result_path = os.path.join(self.results_csv_dir, csv_filename)
    
    def setup_parameters(self):
        """Setup benchmark parameters based on arguments."""
        if self.args.test_run:
            self.isl_osl = [[10, 10]]
            self.max_concurrency = [1]
        else:
            self.isl_osl = self.config.isl_osl
            self.max_concurrency = self.config.max_concurrency
    
    def build_vllm_command(self) -> str:
        """Build the vLLM benchmark command."""
        command = """vllm bench serve \
        --backend vllm \
        --model {model} \
        --percentile-metrics "ttft,tpot,itl,e2el" \
        --dataset-name random \
        --random-range-ratio {random_range_ratio} \
        --random_input_len {random_input_len} \
        --random-output-len {random_output_len} \
        --save-result \
        --num-prompts {num_prompts} \
        --max-concurrency {max_concurrency} \
        --result-dir {results_dir} \
        --ignore-eos \
        --port {port} \
        --result-filename {file_idx}_{random_input_len}isl_{random_output_len}osl_{max_concurrency}con.json"""
        
        if self.args.profile:
            command += " --profile"
        
        return command
    
    def build_sglang_command(self) -> str:
        """Build the SGLang benchmark command."""
        command = """python3 -m sglang.bench_serving \
        --backend sglang \
        --model {model} \
        --dataset-name random \
        --random-input-len {random_input_len} \
        --random-output-len {random_output_len} \
        --num-prompts {num_prompts} \
        --max-concurrency {max_concurrency} \
        --port {port} \
        --output-file {output_file}"""
        
        if self.args.profile:
            command += " --profile"

        return command
    
    def build_base_command(self) -> str:
        """Build the base benchmark command based on backend."""
        if self.backend == "vllm":
            return self.build_vllm_command()
        elif self.backend == "sglang":
            return self.build_sglang_command()
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
    
    def calculate_num_prompts(self, max_concurrency: int) -> int:
        """Calculate number of prompts based on concurrency and profile mode."""
        if self.args.profile:
            return max_concurrency
        else:
            return 8 * max_concurrency    
    
    def generate_result_filename(self, isl: int, osl: int, mc: int) -> str:
        """Generate result filename based on parameters."""
        return f"{self.file_idx}_{isl}isl_{osl}osl_{mc}con.json"
    
    def generate_sglang_output_filename(self, isl: int, osl: int, mc: int) -> str:
        """Generate SGLang output filename based on parameters."""
        return os.path.join(self.results_dir, f"{self.file_idx}_{isl}isl_{osl}osl_{mc}con_sglang.json")
    
    def run_single_benchmark(self, isl: int, osl: int, mc: int):
        """Run a single benchmark with given parameters."""
        base_command = self.build_base_command()
        num_prompts = self.calculate_num_prompts(mc)
        
        if self.backend == "vllm":
            command = base_command.format(
                results_dir=self.results_dir,
                random_input_len=isl,
                random_output_len=osl,
                random_range_ratio=self.random_range_ratio,
                num_prompts=num_prompts,
                max_concurrency=mc,
                port=self.args.port,
                model=self.args.model,
                file_idx=self.file_idx,
            )
            result_filename = self.generate_result_filename(isl, osl, mc)
        
        elif self.backend == "sglang":
            output_file = self.generate_sglang_output_filename(isl, osl, mc)
            command = base_command.format(
                model=self.args.model,
                random_input_len=isl,
                random_output_len=osl,
                num_prompts=num_prompts,
                max_concurrency=mc,  # Fixed: use max_concurrency instead of request_rate
                port=self.args.port,
                output_file=output_file
            )
            result_filename = os.path.basename(output_file)
        
        self.command_map[result_filename] = [command, isl, osl]
        
        print(f"Running {self.backend.upper()} benchmark - ISL: {isl}, OSL: {osl}, Concurrency: {mc}")
        print(f"Command: {command}")
        
        try:
            exit_code = os.system(command)
            if exit_code != 0:
                self.failure_reason = f"{self.backend.upper()} benchmark command failed with exit code {exit_code}"
                print(f"Command failed with exit code: {exit_code}")
                return False
            print(f"Benchmark completed successfully")
        except Exception as e:
            self.failure_reason = f"{self.backend.upper()} benchmark command exception: {str(e)}"
            print(f"Command execution error: {e}")
            return False
        
        self.file_idx += 1
        return True
    
    def run_all_benchmarks(self):
        """Run all benchmark combinations."""
        success_count = 0
        total_count = len(self.isl_osl) * len(self.max_concurrency)
        
        print(f"Starting {total_count} benchmark combinations...")
        
        for idx, isl_osl_pair in enumerate(self.isl_osl):
            if not isinstance(isl_osl_pair, list) or len(isl_osl_pair) != 2:
                print(f"Invalid ISL/OSL pair format: {isl_osl_pair}. Expected [input_length, output_length]")
                continue
                
            isl, osl = isl_osl_pair
            print(f"\n Processing ISL/OSL pair {idx + 1}/{len(self.isl_osl)}: [{isl}, {osl}]")
            
            for mc_idx, mc in enumerate(self.max_concurrency):
                print(f"Concurrency {mc_idx + 1}/{len(self.max_concurrency)}: {mc}")
                if self.run_single_benchmark(isl, osl, mc):
                    success_count += 1
                    print(f"Success")
                else:
                    print(f"Failed benchmark: ISL={isl}, OSL={osl}, Concurrency={mc}")
        
        print(f"\n Benchmark completion: {success_count}/{total_count} successful ({success_count/total_count*100:.1f}%)")
        return success_count == total_count
    
    def run(self):
        """Main entry point to run benchmarks."""
        print(f"Starting {self.backend.upper()} benchmark runs...")
        
        # Run all benchmarks
        all_successful = self.run_all_benchmarks()
        
        if not all_successful:
            print("Some benchmarks failed during execution")
            return False
        
        print("Processing results...")
        try:
            csv_paths = [self.csv_result_path, self.log_result_path]
            self.parse_json_to_csv(self.results_dir, csv_paths, self.command_map)
        except Exception as e:
            self.failure_reason = f"Failed to process results: {str(e)}"
            print(f"Error processing results: {e}")
            return False
        
        time.sleep(2)  # Reduced sleep time
        print('Benchmark ended and parsing data to json')
        return True
    
    def parse_json_to_csv(self, json_folder: str, csv_paths: List[str], command_map: Dict[str, List]):
        """Parse JSON results to CSV format."""
        data_rows = []
        
        print(f"Looking for JSON files in: {json_folder}")
        
        # Get and sort JSON files
        try:
            all_files = os.listdir(json_folder)
            json_files = [f for f in all_files if f.endswith(".json")]
            print(f"Found {len(json_files)} JSON files: {json_files}")
        except Exception as e:
            raise Exception(f"Error reading directory {json_folder}: {e}")
        
        if not json_files:
            raise Exception(f"No JSON result files found in {json_folder}")
        
        # Sort files by the numeric prefix
        def sort_key(filename):
            try:
                return int(filename.split('_')[0])
            except (ValueError, IndexError):
                return float('inf')
        
        json_files.sort(key=sort_key)
        print(f"Processing files in order: {json_files}")
        
        # Process each JSON file
        for filename in json_files:
            filepath = os.path.join(json_folder, filename)
            print(f"Processing: {filename}")
            
            row_data = self.process_json_file(filepath, filename, command_map)
            if row_data:
                data_rows.append(row_data)
                print(f"Successfully processed: {filename}")
            else:
                print(f"Failed to process: {filename}")
        
        if not data_rows:
            raise Exception("No valid data rows generated from JSON files")
        
        print(f" Generated {len(data_rows)} data rows")
        
        # Write to CSV files
        self.write_csv_files(csv_paths, data_rows)
    
    def process_json_file(self, filepath: str, filename: str, command_map: Dict) -> Dict[str, Any]:
        """Process a single JSON file and extract relevant data."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                
            print(f" JSON keys in {filename}: {list(data.keys()) if isinstance(data, dict) else 'Not a dict'}")
            
            # Extract command map data with better error handling
            command_info = command_map.get(filename, [])
            if len(command_info) >= 3:
                client_cmd = command_info[0]
                input_length = str(command_info[1])
                output_length = str(command_info[2])
            else:
                print(f"Incomplete command info for {filename}: {command_info}")
                client_cmd = command_info[0] if len(command_info) > 0 else ""
                input_length = str(command_info[1]) if len(command_info) > 1 else ""
                output_length = str(command_info[2]) if len(command_info) > 2 else ""
            
            # Handle different JSON structures for different backends
            if self.backend == "vllm":
                return self.process_vllm_json(data, filename, client_cmd, input_length, output_length)
            elif self.backend == "sglang":
                return self.process_sglang_json(data, filename, client_cmd, input_length, output_length)
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")
                
        except json.JSONDecodeError as e:
            print(f"Error decoding JSON in file: {filename} - {e}")
            return None
        except FileNotFoundError:
            print(f"File not found: {filepath}")
            return None
        except Exception as e:
            print(f"Error processing JSON file {filename}: {e}")
            return None
    
    def process_vllm_json(self, data: dict, filename: str, client_cmd: str, 
                         input_length: str, output_length: str) -> Dict[str, Any]:
        """Process vLLM JSON data structure."""
        return {
            'model_id': data.get('model_id'),
            'docker_image': self.args.docker_image,
            'tensor_parallel': self.args.tp,
            'backend': 'vLLM',
            'test_configs': filename,
            'input_length': input_length,
            'output_length': output_length,
            'num_prompts': data.get('num_prompts', 0),
            'max_concurrency': data.get('max_concurrency'),
            'request_throughput': data.get('request_throughput'),
            'median_e2el_ms': data.get('median_e2el_ms'),
            'median_ttft_ms': data.get('median_ttft_ms'),
            'median_tpot_ms': data.get('median_tpot_ms'),
            'median_itl_ms': data.get('median_itl_ms'),
            'output_throughput': data.get('output_throughput'),
            'total_token_throughput': data.get('total_token_throughput'),
            'mean_e2el_ms': data.get('mean_e2el_ms'),
            'client_cmd': client_cmd,
            'server_cmd': self.args.server_cmd
        }
    
    def process_sglang_json(self, data: dict, filename: str, client_cmd: str, 
                           input_length: str, output_length: str) -> Dict[str, Any]:
        """Process SGLang JSON data structure."""
        # SGLang might have different field names, adjust as needed
        return {
            'model_id': data.get('model') or data.get('model_id'),
            'docker_image': self.args.docker_image,
            'tensor_parallel': self.args.tp,
            'backend': 'SGLang',
            'test_configs': filename,
            'input_length': input_length,
            'output_length': output_length,
            'num_prompts': data.get('num_prompts', 0),
            'max_concurrency': data.get('concurrency') or data.get('max_concurrency'),
            'request_throughput': data.get('request_throughput') or data.get('throughput'),
            'median_e2el_ms': data.get('median_e2e_latency_ms') or data.get('median_e2el_ms'),
            'median_ttft_ms': data.get('median_ttft_ms') or data.get('median_first_token_latency_ms'),
            'median_tpot_ms': data.get('median_tpot_ms') or data.get('median_per_token_latency_ms'),
            'median_itl_ms': data.get('median_itl_ms'),  # May not exist in SGLang
            'output_throughput': data.get('output_throughput') or data.get('output_token_throughput'),
            'total_token_throughput': data.get('total_throughput') or data.get('total_token_throughput'),
            'mean_e2el_ms': data.get('mean_e2e_latency_ms') or data.get('mean_e2el_ms'),
            'client_cmd': client_cmd,
            'server_cmd': self.args.server_cmd
        }
    
    def write_csv_files(self, csv_paths: List[str], data_rows: List[Dict]):
        """Write data to CSV files."""
        fieldnames = [
            'model_id', 'docker_image', 'tensor_parallel', 'backend', 'test_configs',
            'input_length', 'output_length', 'num_prompts', 'max_concurrency',
            'request_throughput', 'median_e2el_ms', 'median_ttft_ms',
            'median_tpot_ms', 'median_itl_ms', 'output_throughput',
            'total_token_throughput', 'mean_e2el_ms', 'client_cmd', 'server_cmd'
        ]
        
        for output_csv in csv_paths:
            try:
                with open(output_csv, 'w', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(data_rows)
                print(f"CSV saved to {output_csv}")
            except Exception as e:
                print(f"Error writing CSV to {output_csv}: {e}")
                raise


def create_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description="Run benchmark with different request rates and configurations."
    )
    
    parser.add_argument(
        "--config-path",
        type=str,
        default="./configs/configs_example.yaml",
        help="Path to the configuration YAML file (default: ./configs/configs_example.yaml)"
    )
    
    parser.add_argument(
        "--docker-image",
        type=str,
        required=True,
        help="Docker image to use for the benchmark"
    )
    
    parser.add_argument(
        "--tp",
        type=int,
        required=True,
        help="Tensor parallel size"
    )
    
    parser.add_argument(
        "--test_version",
        type=str,
        required=True,
        choices=["vllm", "sglang", "VLLM", "SGLANG"],
        help="Backend version to test (vllm or sglang)"
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model to use for the benchmark (e.g., meta-llama/Llama-3.3-70B-Instruct)"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="Port number to use for the benchmark"
    )
    
    parser.add_argument(
        "--request_rates",
        type=int,
        nargs="+",
        default=[1, 5, 10, 15, 20, 25, 30],
        help="List of request rates to run benchmarks with"
    )
    
    parser.add_argument(
        "--num_prompts",
        type=int,
        default=200,
        help="Number of prompts to use in the benchmark"
    )
    
    parser.add_argument(
        "--max_concurrency",
        type=int,
        nargs="+",
        default=[4, 8, 16, 32, 64, 128],
        help="Maximum concurrency for the benchmark"
    )
    
    parser.add_argument(
        "--server_cmd",
        type=str,
        required=True,
        help="Server side command to run the benchmark"
    )
    
    parser.add_argument(
        "--profile",
        action="store_true",
        default=False,
        help="Whether to profile AMD GPUs"
    )
    
    parser.add_argument(
        "--test_run",
        action="store_true", 
        default=False,
        help="Test run for debugging purposes, will not run the full benchmark"
    )
    
    return parser


def main():
    """Main function."""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    try:
        runner = BenchmarkRunner(args)
        success = runner.run()
        
        if not success:
            print("Benchmark run completed with errors")
            exit(1)
        else:
            print("Benchmark run completed successfully")
            
    except Exception as e:
        print(f"Fatal error during benchmark execution: {e}")
        exit(1)


if __name__ == "__main__":
    main()

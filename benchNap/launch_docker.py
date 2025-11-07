import subprocess
import os
import argparse
import yaml
import datetime

def launch_docker(device, hf_dir, image, backend):
    home = os.path.expanduser("~")
    if device == "amd":
        docker_cmd = [
            "docker", "run", "-it", "--rm", 
            "--cap-add=SYS_PTRACE",
            "--security-opt", "seccomp=unconfined",
            "--device=/dev/kfd",
            "--device=/dev/dri",
            "-v", f"{os.getcwd()}:/workspace",
            "-w", "/workspace",
            "--group-add", "video",
            "--ipc=host",  
            "--network=host",
            "-v", f"{hf_dir}:/hf_cache",
            "--env", "HUGGINGFACE_HUB_CACHE=/hf_cache",                    
            "-v", f"{home}/.ssh:/root/.ssh",                                                                  
            image
        ]
    elif device == "nv":
        docker_cmd = [
            "docker", "run", "--gpus", "all", "--rm",
            "--ipc=host",
            "--ulimit","memlock=-1",
            "--ulimit","stack=67108864",
            "-it",
            "-v", f"{os.getcwd()}:/workspace",
            "--entrypoint", "/bin/bash",   
            "--network=host",
            "-v", f"{hf_dir}:/hf_cache",
            "--env", "HUGGINGFACE_HUB_CACHE=/hf_cache",         
            "-v", f"{home}/.ssh:/root/.ssh",                      
            image
        ]
    else:
        raise ValueError("Device must be either 'amd' or 'nv'.")

    save_image_to_yaml(device, image, backend, docker_cmd)
    print(f"[SYSTEM] Launching Docker container for {device.upper()}...")
    subprocess.run(docker_cmd)
    
def parse_arguments():
    parser = argparse.ArgumentParser(description="Launch vLLM Docker container based on device type.")
    parser.add_argument("--device", type=str, required=True, choices=["amd", "nv"],
                        help="Target device to use (amd or nvidia)")
    parser.add_argument("--image", type=str,
                        help="Custom Docker image to use. If not specified, it uses the latest version")
    parser.add_argument("--hf-dir", type=str, required=True,
                        help="Directory for Hugging Face cache or model")
    parser.add_argument("--backend", type=str, required=True, choices=["vllm", "sglang", "trtllm"],
                        help="Backend to use (vllm, sglang, or trtllm)")
    return parser.parse_args()

def get_default_image(device, backend):
    if backend == "vllm":
        defaults = {
            "amd": "rocm/vllm:latest",
            "nv": "vllm/vllm-openai:latest"
        }
    elif backend == "sglang":
        defaults = {
            "amd": "rocm/sgl-dev:v0.5.1.post3-rocm630-mi30x-20250831",
            "nv": "lmsysorg/sglang:latest"
        }
    elif backend == "trtllm":
        defaults = {            
            "nv": "nvcr.io/nvidia/tensorrt-llm/release:1.1.0rc2"
        }
    else:
        raise ValueError("Backend must be one of 'vllm', 'sglang', or 'trtllm'.")
   
    return defaults[device]

def save_image_to_yaml(device, image, backend, docker_cmd):
    """Save the Docker image to a YAML file."""
    docker_cmd = " ".join(docker_cmd)
    yaml_data = {"image": image, "timestamp": datetime.datetime.now().isoformat(), "device": device, "backend": backend, "docker_cmd": docker_cmd}    
    file_name = f"docker_image.yaml"
    with open(file_name, "w") as f:
        yaml.dump(yaml_data, f)
    print(f"[SYSTEM] Docker image saved to {file_name}")

if __name__ == "__main__":
    args = parse_arguments()
    
    # Use provided image or default based on device
    image = args.image if args.image else get_default_image(args.device, args.backend)    
    launch_docker(args.device, args.hf_dir, image, args.backend)        

from huggingface_hub import snapshot_download
import argparse
import yaml

def parse_yaml_models(yaml_path):
    """
    Parse a YAML file to extract model repository ids.

    Args:
        yaml_path (str): Path to the YAML configuration file.

    Returns:
        list: List of model repository ids.
    """
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
    return [item["model"] for item in config.get("model_configs", [])]

def download_model(repo_id, cache_dir):
    """
    Download a model from Hugging Face Hub.

    Args:
        repo_id (str): Model repository id (e.g., 'meta-llama/Llama-3.1-8B').
        cache_dir (str): Directory to store the downloaded model.      

    Returns:
        str: Path to the downloaded model.
    """
    try:
        return snapshot_download(
            allow_patterns=["*.safetensors"],
            repo_id=repo_id,       
            local_files_only=False,
            cache_dir=cache_dir,
        )
    except:
        return "Failed to download model: {repo_id}"

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Download models from Hugging Face Hub.")        
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--hf-dir", type=str, default="/hf_cache", help="Directory to store downloaded models")
    args = parser.parse_args()
    
    model_repo = parse_yaml_models(args.config)    
    for mr in model_repo:
        path = download_model(mr, args.hf_dir)
        print(f"Model downloaded to: {path}")
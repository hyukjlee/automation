import argparse
import csv
import shutil
import subprocess
from pathlib import Path
import numpy as np
import requests
from huggingface_hub import get_safetensors_metadata

# Classification rules
CATEGORY_RULES = {
    "VLM(multi-modal)": [
        "image-text-to-text",
        "image-to-text",
        "multimodal",
        "visual-question-answering",
        "any-to-any",
        "text-to-image",
    ],
    "Embedding": ["feature-extraction", "sentence-similarity"],
    "LLM": ["text-generation", "causal-lm", "conversational"],
}
MAX_MODELS = 100
AIM_TECH_REPO_NAME = "aim-tech"
AIM_TECH_TARGET_CSV = Path("reports/trendingModels/models_info.csv")
DTYPE_SIZE_MAP = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "F8_E4M3": 1, "F8": 1, "F4": 0.5, 'I64': 8, "I8": 1, 'F64': 8, 'I32': 4, 'I16': 2, 'BOOL': 1}

#metadata.files_metadata['model-0001-of-0032.safetensors'].tensors.keys()
#-->example:
#dict_keys(['final_layer.model.0.emb_layers.1.bias', 'final_layer.model.0.emb_layers.1.weight', 'final_layer.model.0.in_layers.0.bias', 'final_layer.model.0.in_layers.0.weight', 'final_layer.model.0.in_layers.2.bias', 'final_layer.model.0.in_layers.2.weight', 'final_layer.model.0.out_layers.0.bias', 'final_layer.model.0.out_layers.0.weight', 'final_layer.model.0.out_layers.3.bias', 'final_layer.model.0.out_layers.3.weight', 'final_layer.model.0.skip_connection.bias',


def parse_safetensor_data(model_id):
    metadata = get_safetensors_metadata(model_id)     
    return metadata

def fetch_trending_models(max_models=MAX_MODELS):
    url = "https://huggingface.co/api/models"
    params = {
        "sort": "trendingScore",
        "direction": -1,
        "limit": max_models,
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    models = response.json()
    max_downloads = max(model['downloads'] for model in models)
    max_trending = max(model['trendingScore'] for model in models)
    return models, max_downloads, max_trending

def classify_model(model):
    pipeline_tag = model.get("pipeline_tag")
    if pipeline_tag:
        for category, keywords in CATEGORY_RULES.items():
            if pipeline_tag in keywords:
                return category
    for category, keywords in CATEGORY_RULES.items():
        if any(tag in model.get("tags", []) for tag in keywords):
            return category
    return "Other"

def calculate_final_score(trending, downloads, max_trending, max_downloads):
    norm_trending = trending / max_trending
    norm_downloads = np.log10(downloads + 1) / np.log10(max_downloads + 1)
    base_score = 0.6 * norm_trending + 0.4 * norm_downloads
    recency_boost = 0.1 if norm_trending > 0.9 else 0.0
    return base_score + recency_boost

def calculate_model_size(dtype_parameter):
    total_bytes = 0
    for dtype, param_count in dtype_parameter.items():
        if dtype not in DTYPE_SIZE_MAP:
            return "Unsupported"
        bytes_per_param = DTYPE_SIZE_MAP[dtype]
        size_in_bytes = param_count * bytes_per_param
        total_bytes += size_in_bytes
    
    total_gb = round(total_bytes / (1024 ** 3), 2)
    return total_gb


def extract_model_info(model, max_trending, max_downloads):
    category = classify_model(model)
    if category == "Other":
        return None
    trending_score = model.get("trendingScore", 0)
    downloads = model.get("downloads", 0)    
    normalized_score = calculate_final_score(trending_score, downloads, max_trending, max_downloads)
    
    try:
        metadata = parse_safetensor_data(model.get("id"))
        dtype_parameter = metadata.parameter_count
        model_size = calculate_model_size(dtype_parameter)
    except:
        model_size = ""
        dtype_parameter = ""
    
    return {
        "model_id": model.get("id"),
        "pipeline_tag": model.get("pipeline_tag"),
        "category": category,
        "normalized_score": round(normalized_score, 2),
        "trending_score": trending_score,
        "downloads": downloads,
        "likes": model.get("likes", 0),
        "dtype_parameter": dtype_parameter,
        "model_size(GB)": model_size,
        "base_model_tag": next((tag.split(":", 1)[1] for tag in model.get("tags", []) if tag.startswith("base_model:")), None),
        #"config": configs,
        #"tags": model.get("tags", []),
    }


def save_models_to_csv(models_info, filename="models_info.csv"):
    if not models_info:
        print("No models to save.")
        return

    models_info.sort(key=lambda x: x["normalized_score"], reverse=True)
    keys = models_info[0].keys()
    with open(filename, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(models_info)


def run_git_command(args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def upload_csv_via_git(csv_path, repo_root, target_relative_path):
    repo_root = Path(repo_root).resolve()
    target_path = repo_root / target_relative_path

    if not repo_root.exists():
        print("aim-tech repository not found at", repo_root)
        return

    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, target_path)

    status_result = subprocess.run(
        ["git", "status", "--porcelain", str(target_relative_path)],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )

    if not status_result.stdout.strip():
        print("No changes detected for", target_relative_path)
        return

    try:
        run_git_command(["add", str(target_relative_path)], cwd=repo_root)
        run_git_command(["commit", "-m", "Update trending models CSV"], cwd=repo_root)
        run_git_command(["push"], cwd=repo_root)
        print("CSV uploaded via git to", target_relative_path)
    except subprocess.CalledProcessError as exc:
        print("Git command failed:", exc)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fetch trending models and optionally upload the CSV to the aim-tech repository."
    )
    parser.add_argument(
        "--max-models",
        type=int,
        default=MAX_MODELS,
        help="Number of trending models to fetch from Hugging Face.",
    )
    parser.add_argument(
        "--csv-filename",
        default="models_info.csv",
        help="Filename for the generated CSV.",
    )
    parser.add_argument(
        "--git",
        action="store_true",
        help="Upload the CSV file to the aim-tech repo using git.",
    )
    args = parser.parse_args()

    models, max_downloads, max_trending = fetch_trending_models(max_models=args.max_models)
    models_info = []
    for model in models:
        info = extract_model_info(model, max_trending, max_downloads)
        if info:
            models_info.append(info)

    save_models_to_csv(models_info, filename=args.csv_filename)

    if args.git and models_info:
        csv_path = Path(args.csv_filename).resolve()
        repo_base = Path(__file__).resolve().parents[1] / AIM_TECH_REPO_NAME
        upload_csv_via_git(csv_path, repo_base, AIM_TECH_TARGET_CSV)
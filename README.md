## Overview

This repository automates the generation of raw data that powers the **Profile** tab in `vLLM_dashboard`. It provides helper scripts to scrape model metadata, build trending model lists, and execute kernel profilers end-to-end.

## Architecture Workflow

1. **Collect model metadata**  
   Run `extract_model_info.py` to pull tensor shapes and FLOPs directly from Hugging Face without downloading full weights:
   ```bash
   python3 extract_model_info.py \
     --repo-id openai/gpt-oss-120b \
     --csv-path info.csv \
     --sequence-length 1
   ```
2. **Prepare model list**  
   - Use your own CSV that matches `example_model_info.csv`, **or**  
   - Generate one automatically via `trendingModels.py`.

## Kernel Profile Generation

Execute `automate_main.py` to launch profiling across the models described in your CSV:
```bash
python3 automate_main.py \
  --device amd \
  --model-info example_model_info.csv \
  --docker-image rocm/vllm-dev:nightly \
  --backend vllm \
  --hf-dir /home/amd/models \
  --hf-token $HF_TOKEN \
  --gpu mi300x
```

When the run completes, results are written under `./data/$DATE/profile`. Refer to the “Repeated Blocks" sheet to review the Kernel Profile section.
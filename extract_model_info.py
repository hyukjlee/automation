import argparse
import csv
import math
from typing import Any, Iterable, Optional, Tuple

from huggingface_hub import get_safetensors_metadata

try:
    from transformers import AutoConfig  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    AutoConfig = None


def collect_layer_tensors(
    repo_meta: Any,
    prefix: str,
) -> Iterable[Tuple[str, int, Tuple[int, ...], str]]:
    """Yield (tensor_name, param_count, shape, dtype) for tensors matching prefix."""
    if not prefix.endswith("."):
        prefix = f"{prefix}."

    for file_meta in repo_meta.files_metadata.values():
        for tensor_name, tensor_info in file_meta.tensors.items():
            if tensor_name.startswith(prefix):
                shape = tuple(tensor_info.shape)
                param_count = tensor_info.parameter_count
                dtype = tensor_info.dtype
                yield tensor_name, param_count, shape, dtype


def guess_input_size(shape: Tuple[int, ...]) -> str:
    """Return a human readable input size guess based on the tensor shape."""
    if not shape:
        return "n/a"

    # For matrices, the last dimension usually corresponds to the input width.
    if len(shape) >= 2:
        return str(shape[-1])

    # For vectors (e.g. bias), there is no separate input dimension.
    return str(shape[0])


def format_human_readable(number: int) -> str:
    return f"{number:,}"


class FlopContext:
    def __init__(
        self,
        batch_size: int,
        sequence_length: int,
        num_heads: Optional[int],
        head_dim: Optional[int],
        moe_top_k: Optional[int],
        moe_expert_count: Optional[int],
    ) -> None:
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.moe_top_k = moe_top_k
        self.moe_expert_count = moe_expert_count

    @property
    def tokens(self) -> int:
        return self.batch_size * self.sequence_length


def is_flash_attention_tensor(name: str, shape: Tuple[int, ...]) -> bool:
    return "attention" in name and len(shape) >= 4


def is_moe_tensor(name: str) -> bool:
    lower = name.lower()
    return "moe" in lower or "expert" in lower or "experts" in lower


def elementwise_flops(length: int, ctx: FlopContext) -> Tuple[int, str]:
    tokens = ctx.tokens or 1
    flops = tokens * length
    return flops, f"{tokens}*{length} (elementwise)"


def estimate_flops(
    tensor_name: str,
    shape: Tuple[int, ...],
    ctx: FlopContext,
) -> Tuple[int, str]:
    """Estimate FLOPs and provide the formula used."""
    if not shape:
        return 0, "0 (no shape)"

    if is_flash_attention_tensor(tensor_name, shape):
        batch = max(ctx.batch_size, 1)
        seqlen = max(ctx.sequence_length, 1)
        num_heads = ctx.num_heads or 1
        head_dim = ctx.head_dim or 1
        flops = 2 * batch * (seqlen**2) * num_heads * head_dim
        formula = f"4*{batch}*{seqlen}^2*{num_heads}*{head_dim}/2"
        return flops, formula

    if is_moe_tensor(tensor_name):
        tokens = max(ctx.tokens, 1)
        top_k = ctx.moe_top_k or 1
        if len(shape) < 2:
            flops = 2 * tokens * top_k * shape[0]
            formula = f"2*{tokens}*{top_k}*{shape[0]}"
            return flops, formula

        K = shape[-1]
        total_output = shape[-2]
        expert_count = ctx.moe_expert_count or 1
        if expert_count > 0:
            N = math.ceil(total_output / expert_count)
        else:
            N = total_output
        flops = int(2.0 * tokens * top_k * K * N)
        formula = f"2*{tokens}*{top_k}*{K}*{N}"
        return flops, formula

    if len(shape) == 1:
        return elementwise_flops(shape[0], ctx)

    if len(shape) == 2:
        M = max(ctx.tokens, 1)
        N = shape[0]
        K = shape[1]
        flops = 2 * M * N * K
        formula = f"2*{M}*{N}*{K}"
        return flops, formula

    # Fallback: multiply dimensions
    product = 1
    for dimension in shape:
        product *= dimension
    return product, f"{'×'.join(str(d) for d in shape)} (fallback)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect safetensors metadata for a specific layer to see tensor shapes "
            "and parameter counts without downloading the full weights."
        )
    )
    parser.add_argument(
        "--repo-id",
        default="meta-llama/Llama-3.1-8B",
        help="Hugging Face repository ID to inspect.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional revision (branch, tag or commit hash).",
    )
    parser.add_argument(
        "--layer-index",
        type=int,
        default=0,
        help="Layer index to inspect (used when --prefix is not provided).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help=(
            "Optional tensor name prefix to filter on (e.g. 'model.layers.0'). "
            "If provided, --layer-index is ignored."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Assumed batch size for FLOPs estimation (default: 1).",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Assumed sequence length for FLOPs estimation. "
        "Defaults to config.max_position_embeddings when available, otherwise 1.",
    )
    parser.add_argument(
        "--num-attention-heads",
        type=int,
        default=None,
        help="Override number of attention heads (falls back to model config).",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        default=None,
        help="Override attention head dimension (falls back to hidden_size/num_heads).",
    )
    parser.add_argument(
        "--moe-top-k",
        type=int,
        default=None,
        help="Top-k experts used per token for MoE FLOPs estimation.",
    )
    parser.add_argument(
        "--moe-expert-count",
        type=int,
        default=None,
        help="Total number of experts per MoE layer.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom code when loading configuration metadata.",
    )
    parser.add_argument(
        "--csv-path",
        default=None,
        help="Optional path to save tensor information as CSV.",
    )

    args = parser.parse_args()

    layer_prefix = args.prefix or f"model.layers.{args.layer_index}"

    try:
        repo_meta = get_safetensors_metadata(
            repo_id=args.repo_id,
            revision=args.revision,
        )
        #import pdb; pdb.set_trace()
    except Exception as error:  # pragma: no cover - CLI helper
        raise SystemExit(f"Failed to fetch metadata: {error}") from error

    config = None
    if AutoConfig is not None:
        try:
            config = AutoConfig.from_pretrained(
                args.repo_id,
                revision=args.revision,
                trust_remote_code=args.trust_remote_code,
            )
        except Exception:
            config = None

    sequence_length = args.sequence_length
    if sequence_length is None:
        if config is not None and getattr(config, "max_position_embeddings", None):
            sequence_length = int(config.max_position_embeddings)
        else:
            sequence_length = 1

    num_heads = args.num_attention_heads
    if num_heads is None and config is not None:
        num_heads = getattr(config, "num_attention_heads", None)

    head_dim = args.head_dim
    if head_dim is None and config is not None:
        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is not None and num_heads:
            head_dim = hidden_size // num_heads

    moe_top_k = args.moe_top_k
    if moe_top_k is None and config is not None:
        moe_top_k = getattr(config, "num_experts_per_tok", None) or getattr(config, "moe_top_k", None)

    moe_expert_count = args.moe_expert_count
    if moe_expert_count is None and config is not None:
        moe_expert_count = getattr(config, "num_local_experts", None) or getattr(config, "num_experts", None)

    flop_context = FlopContext(
        batch_size=args.batch_size,
        sequence_length=sequence_length,
        num_heads=num_heads,
        head_dim=head_dim,
        moe_top_k=moe_top_k,
        moe_expert_count=moe_expert_count,
    )

    tensors = list(collect_layer_tensors(repo_meta, layer_prefix))

    if not tensors:
        layer_hints = {}
        for file_meta in repo_meta.files_metadata.values():
            for tensor_name in file_meta.tensors:
                parts = tensor_name.split(".")
                if "layers" in parts:
                    idx = parts.index("layers")
                    base_prefix = ".".join(parts[: idx + 1])
                    layer_idx = parts[idx + 1] if len(parts) > idx + 1 else "?"
                    layer_hints.setdefault(base_prefix, set()).add(layer_idx)

        if layer_hints:
            formatted_hints = []
            for base_prefix, indices in sorted(layer_hints.items()):
                sorted_indices = sorted(indices, key=lambda value: int(value) if value.isdigit() else value)
                if len(sorted_indices) > 10:
                    indices_preview = ", ".join(sorted_indices[:10]) + ", ..."
                else:
                    indices_preview = ", ".join(sorted_indices)
                formatted_hints.append(f"{base_prefix} -> [{indices_preview}]")
            hint_msg = "; ".join(formatted_hints)
        else:
            hint_msg = "no '.layers.' prefixes detected"

        raise SystemExit(
            f"No tensors found for prefix '{layer_prefix}'. "
            f"Detected layer prefixes: {hint_msg}"
        )

    total_params = 0
    total_self_attn_flops = 0
    print(f"Repository: {args.repo_id}")
    if args.revision:
        print(f"Revision: {args.revision}")
    print(f"Layer prefix: {layer_prefix}\n")
    print(
        f"Assumptions -> batch_size: {flop_context.batch_size}, "
        f"sequence_length: {flop_context.sequence_length}, "
        f"num_heads: {flop_context.num_heads or 'n/a'}, "
        f"head_dim: {flop_context.head_dim or 'n/a'}, "
        f"moe_top_k: {flop_context.moe_top_k or 'n/a'}, "
        f"moe_expert_count: {flop_context.moe_expert_count or 'n/a'}\n"
    )

    csv_rows = []
    for tensor_name, param_count, shape, dtype in tensors:
        total_params += param_count
        input_size = guess_input_size(shape)
        flops, formula = estimate_flops(tensor_name, shape, flop_context)
        is_self_attn = "self_attn" in tensor_name
        is_weight = "weight" in tensor_name
        if is_self_attn:
            total_self_attn_flops += flops
        line = f"{tensor_name} :: shape={shape} | dtype={dtype}"
        if is_self_attn and is_weight:
            line += (
                f" | flops≈{format_human_readable(flops)} ({formula})"
            )
        print(line)
        csv_rows.append(
            {
                "tensor_name": tensor_name,
                "shape": "x".join(str(dim) for dim in shape) if shape else "n/a",
                "dtype": dtype,
                "params": param_count,
                "input_size": input_size,
                "is_self_attn": is_self_attn,
                "is_weight": is_weight,
                "flops": flops if (is_self_attn and is_weight) else "",
                "flop_formula": formula if (is_self_attn and is_weight) else "",
            }
        )

    print("\nTotals")
    print(f"Parameters in prefix: {format_human_readable(total_params)}")
    print(f"Estimated self_attn FLOPs: {format_human_readable(total_self_attn_flops)}")
    if args.csv_path:
        fieldnames = [
            "tensor_name",
            "shape",
            "dtype",
            "params",
            "input_size",
            "is_self_attn",
            "is_weight",
            "flops",
            "flop_formula",
        ]
        with open(args.csv_path, "w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)
        print(f"Tensor info saved to {args.csv_path}")


if __name__ == "__main__":
    main()

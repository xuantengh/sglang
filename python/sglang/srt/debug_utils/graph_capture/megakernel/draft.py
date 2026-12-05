"""Block-FP8 copies of an MTP draft model's BF16 projections, served by SGLang's block-FP8 linear (DeepGEMM on SM90).

The draft only proposes tokens and the target verifies them, so the draft's
precision moves the acceptance rate, never the output.
"""

import logging
import types

import torch

from sglang.srt.debug_utils.graph_capture.megakernel.sm90 import lowm_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import reduce_moe_output
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import dispatch_w8a8_block_fp8_linear
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

logger = logging.getLogger(__name__)

_BLOCK = 128
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def quantize_block_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] BF16 -> E4M3 [N, K] and FP32 dequant scales [ceil(N / 128), K / 128]."""
    n, k = weight.shape
    rows = (n + _BLOCK - 1) // _BLOCK * _BLOCK
    padded = torch.zeros(rows, k, dtype=torch.float32, device=weight.device)
    padded[:n] = weight.float()
    blocks = padded.view(rows // _BLOCK, _BLOCK, k // _BLOCK, _BLOCK)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    scale = amax / _FP8_MAX
    codes = (blocks / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    codes = codes.view(rows, k)[:n].contiguous()
    return codes, scale.view(rows // _BLOCK, k // _BLOCK).contiguous()


def _admits(weight: torch.Tensor) -> bool:
    return weight.dim() == 2 and weight.dtype == torch.bfloat16


def _fp8_forward(x: torch.Tensor, codes, scales, fallback):
    # Measured faster than lowm_wgmma.cu on the draft's shapes (logs/tmp/check_lowm_wgmma_ring.py).
    if x.dim() == 2 and x.shape[0] > 0 and x.dtype == torch.bfloat16:
        return dispatch_w8a8_block_fp8_linear([_BLOCK, _BLOCK])(
            input=x,
            weight=codes,
            block_size=[_BLOCK, _BLOCK],
            weight_scale=scales,
            input_scale=None,
            bias=None,
        )
    return fallback(x)


def install_draft_fp8(model: torch.nn.Module) -> list[str]:
    """Serve the draft's lm_head and its `fc` (eh_proj) from block-FP8 copies; returns what was patched."""
    patched = []

    fc = model.fc
    if isinstance(fc, torch.nn.Linear) and fc.bias is None and _admits(fc.weight):
        codes, scales = quantize_block_fp8(fc.weight.data)
        if fc.weight.shape[0] % _BLOCK == 0:
            original = fc.forward
            fc.forward = lambda x, c=codes, s=scales, f=original: _fp8_forward(
                x, c, s, f
            )
            patched.append(f"fc {tuple(fc.weight.shape)}")

    head = model.lm_head.weight
    processor = model.logits_processor
    if _admits(head):
        codes, scales = quantize_block_fp8(head.data)
        if head.shape[1] % _BLOCK == 0:
            original = processor._compute_lm_head

            def compute_lm_head(
                self, hidden_states, lm_head, embedding_bias=None, *, out=None
            ):
                if lm_head.weight is head and embedding_bias is None:
                    return _fp8_forward(
                        hidden_states,
                        codes,
                        scales,
                        lambda x: original(x, lm_head, embedding_bias, out=out),
                    )
                return original(hidden_states, lm_head, embedding_bias, out=out)

            processor._compute_lm_head = types.MethodType(compute_lm_head, processor)
            patched.append(f"lm_head {tuple(head.shape)}")

    logger.info("draft block-FP8 projections: %s", patched)
    return patched


def _block_fp8(layer: torch.nn.Module, shape: tuple[int, int]) -> bool:
    method = layer.quant_method
    return (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and tuple(layer.weight.shape) == shape
    )


def _moe_admits(block: Qwen2MoeSparseMoeBlock) -> bool:
    experts, shared = block.experts, block.shared_expert
    return (
        not block._use_mega_moe
        and not block.enable_shared_expert_fusion
        and shared is not None
        and block.shared_expert_gate is not None
        and _block_fp8(shared.gate_up_proj, (256, 4096))
        and _block_fp8(shared.down_proj, (4096, 128))
        and lowm_moe.admits(
            w13=experts.w13_weight, w2=experts.w2_weight, block_shape=[128, 128]
        )
    )


def _lowm_block_forward(block: Qwen2MoeSparseMoeBlock, original):
    experts, shared = block.experts, block.shared_expert
    gate = block.shared_expert_gate.weight.view(-1)

    def forward(hidden_states, forward_batch=None, defer_finalize=False):
        x = hidden_states.view(-1, hidden_states.shape[-1])
        if (
            defer_finalize
            or not 0 < x.shape[0] <= lowm_moe.SE_MAX_ROWS
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
        ):
            return original(hidden_states, forward_batch, defer_finalize)

        router_logits, _ = block.gate(x)
        topk = block.topk(x, router_logits)
        assert isinstance(topk, StandardTopKOutput)
        out = lowm_moe.lowm_moe_se(
            x,
            topk.topk_ids.to(torch.int32).contiguous(),
            topk.topk_weights.contiguous(),
            experts.w13_weight,
            experts.w13_weight_scale_inv,
            experts.w2_weight,
            experts.w2_weight_scale_inv,
            shared.gate_up_proj.weight,
            shared.gate_up_proj.weight_scale_inv,
            shared.down_proj.weight,
            shared.down_proj.weight_scale_inv,
            gate,
        )
        return reduce_moe_output(out) if block.reduce_results else out

    return forward


def install_draft_moe(model: torch.nn.Module) -> int:
    """The draft's MoE blocks through sm90/lowm_moe_se.cu at few rows; returns how many."""
    count = 0
    for block in model.modules():
        if isinstance(block, Qwen2MoeSparseMoeBlock) and _moe_admits(block):
            lowm_moe.build_se(device=block.experts.w13_weight.device)
            block.forward = _lowm_block_forward(block, block.forward)
            count += 1
    logger.info("draft MoE blocks on lowm_moe_se: %d", count)
    return count

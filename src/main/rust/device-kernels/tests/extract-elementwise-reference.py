"""Extract the original device definitions for the standalone differential test."""

from pathlib import Path
import re
import sys


def definition(source, name):
    start = re.search(
        rf"^(?:static )?__(?:global|device)__[^{{;]*?\b{re.escape(name)}\s*\(",
        source,
        re.MULTILINE,
    )
    if start is None:
        raise ValueError(f"CUDA definition missing: {name}")
    body = source.index("{", start.end())
    depth = 1
    for end in range(body + 1, len(source)):
        if source[end] == "{":
            depth += 1
        elif source[end] == "}":
            depth -= 1
            if depth == 0:
                return source[start.start():end + 1]
    raise ValueError(f"CUDA definition unclosed: {name}")


root, output = map(Path, sys.argv[1:])
kernels = (root / "jgpt_cuda_extra_kernels_launches.inl").read_text()
device = (root / "jgpt_cuda_extra_jni_device.inl").read_text()
names = """
jgpt_extra_kernel_linear_idx_ll gelu_tanh_dev gelu_kernel sigmoid_kernel
dropout_mix64 dropout_seed_for_step dropout_keep_scale dropout_write_one
dropout_kernel dropout_kernel_from_step_seed residual_dropout_add_from_step_seed_kernel
mul_kernel mul_scalar_kernel scale_inplace_kernel scale_inplace_kernel_extra
sum_squares_kernel float_to_double_kernel multiply_bwd_kernel accumulate_add_kernel
accumulate_scaled_add_kernel gelu_bwd_kernel sigmoid_clamped_dev swiglu_act_kernel
swiglu_bwd_kernel sigmoid_bwd_kernel relu_bwd_kernel float_token_ids_to_int32_kernel
transpose_2d_last_kernel transpose_last2_3d_kernel apply_causal_mask_3d_kernel add_mask_inplace_kernel
split_heads_kernel concat_heads_kernel kv_heads4d_to_cache_kernel add_position_embedding_broadcast_kernel
embedding_token_fwd_kernel embedding_token_fwd_kernel_fp16 embedding_token_bwd_kernel
embedding_position_bwd_kernel rope_4d_kernel rope_4d_bwd_kernel
warpReduceMax32 warpReduceSum32 blockReduceMaxSum256 blockReduceMax256 blockReduceSum256
softmax_last_dim_kernel softmax_last_dim_kernel_fp16 softmax_last_dim_block_kernel
softmax_scaled_masked_block_kernel softmax_scaled_masked_inplace_block_kernel
softmax_last_dim_bwd_kernel softmax_last_dim_bwd_block_kernel
cross_entropy_softmax_grad_loss_kernel cross_entropy_softmax_grad_loss_kernel_fp16
cross_entropy_softmax_grad_loss_kernel_i32 cross_entropy_softmax_grad_loss_kernel_fp16_i32
cross_entropy_softmax_grad_loss_block_kernel cross_entropy_softmax_grad_loss_block_kernel_fp16
layer_norm_fwd_kernel layer_norm_bwd_kernel rms_norm_fwd_kernel rms_norm_fwd_block_kernel
rms_norm_bwd_kernel rms_norm_bwd_block_kernel fused_rms_norm_matmul_kernel
adamw_step_kernel adamw_step_kernel_segments
""".split()
constants = re.findall(r"^static constexpr int kSoftmax[^;]+;", kernels, re.MULTILINE)
definitions = constants + [definition(kernels, name) for name in names]
device_names = """
any_nonfinite_kernel lm_head_candidate_logits_kernel gather_logits_by_ids_kernel
sampled_ce_first_slot_kernel sampled_lm_head_dhidden_kernel sampled_lm_head_dw_kernel
""".split()
definitions.extend(definition(device, name) for name in device_names)
fp16_flash = (root / "jgpt_cuda_flash_attn_fp16.inl").read_text()
flash_constants = re.findall(r"^static constexpr int kFa(?:Dh|Br|Bc)\s*=.*?;", kernels, re.MULTILINE)
definitions.extend(flash_constants)
definitions.extend(re.findall(r"^static constexpr int kFaTc\w+\s*=.*?;", fp16_flash, re.MULTILINE))
for name in "flash_attn_fwd_kernel flash_attn_compute_D_kernel flash_attn_bwd_dkdv_kernel flash_attn_bwd_dq_kernel".split():
    definitions.append(definition(kernels, name))
for name in "flash_attn_fwd_kernel_tc flash_attn_bwd_dkdv_kernel_fp16 flash_attn_bwd_dq_kernel_fp16".split():
    definitions.append(definition(fp16_flash, name))
output.write_text("\n\n".join(definitions) + "\n")

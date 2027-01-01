"""
Parallelization of the TinyImagesUltra transformer.

Applies:
    - Model-specific parallelism
    - Activation checkpointing
    - torch.compile
    - DDP / FSDP / HSDP

For now only Data Parallelism is implemented, as we are testing on a single 8xGPU node first.
Tensor- & Sequence Parallelism, as well as, Context-, Pipeline-, and Expert Parallelism are not yet supported.
Low-precision training will become relevant once we move to Hopper & Blackwell.
"""

from torchtitan.config import (
    CompileConfig,
    ParallelismConfig,
    TORCH_DTYPE_MAP,
    TrainingConfig,
)

from torchtitan.distributed import ParallelDims
from torchtitan.distributed.activation_checkpoint import (
    ActivationCheckpointingConfig,
)
from torchtitan.distributed.compile import apply_compile
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    resolve_fsdp_mesh,
)

from .model import TinyImagesModel


def parallelize_tiny_images(
    model: TinyImagesModel,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: CompileConfig | None,
    ac_config: ActivationCheckpointingConfig,
    dump_folder: str,
    skip_dp: bool = False,
) -> TinyImagesModel:
    """
    Apply composable parallelism and training optimizations.

    Data parallelism is delegated to TorchTitan's shared decoder
    implementation, supporting replicated and sharded training.
    """

    # Apply model-specific sharding configurations.
    # Recursively visits all TorchTitan Module children.
    # https://github.com/OpenSenseNova/torchtitan/blob/ea7bba3ea723ea81d93d200432001ed822cd842c/torchtitan/protocols/module.py#L249
    model.parallelize(parallel_dims) 

    # Activation checkpointing.
    if ac_config is not None:
        ac_config.build(
            dump_folder=dump_folder,
        ).apply(model)

    # Compile transformer blocks after activation checkpointing
    # and before applying data parallelism.
    model_compile_enabled = (
        compile_config is not None
        and "model" in compile_config.components
    )

    if model_compile_enabled:
        apply_compile(
            model,
            compile_config=compile_config,
            parallel_dims=parallel_dims,
        )

    # Allow loading an unsharded model for inference.
    if skip_dp:
        return model

    # Resolve the data-parallel mesh.
    dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(
        parallel_dims,
    )

    # Apply TorchTitan's shared data-parallel implementation.
    apply_fsdp_to_decoder(
        model,
        dp_mesh,
        param_dtype=TORCH_DTYPE_MAP[
            training.mixed_precision_param
        ],
        reduce_dtype=TORCH_DTYPE_MAP[
            training.mixed_precision_reduce
        ],
        pp_enabled=parallel_dims.pp_enabled,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=(
            parallelism.fsdp_reshard_after_forward
        ),
        dp_mesh_dims=dp_mesh_dims,
        symm_mem_scope=parallelism.fsdp_symm_mem_scope,
    )

    return model

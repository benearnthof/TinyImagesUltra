# nice to have for profiling later
uv add jax 

uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe overfit \
    --steps 10 \
    --output-dir ./outputs/overfit-smoke

# INFO - step: 10  loss:  5.93804  grad_norm:  0.2172  memory:  0.13GiB(0.40%)  tps: 103,923  tflops: 0.82  mfu: N/A

uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe overfit \
    --output-dir ./outputs/overfit

# overfit test on 4.5M parameter model looks good.
# INFO - step: 980  loss:  0.00000  grad_norm:  0.0000  memory:  0.86GiB(2.74%)  tps: 224,084  tflops: 12.80  mfu: N/A

# running the medium model @38M params
# INFO - Model TinyImagesModel.Config size: 38,057,984 total parameters, 38,057,984 architecturally active parameters
# INFO - step: 240  loss:  4.52165  grad_norm:  0.3821  memory: 11.88GiB(37.90%)  tps: 158,366  tflops: 53.97  mfu: N/A
uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe cifar10_medium \
    --output-dir ./outputs/medium

# large model
#  INFO - Model TinyImagesModel.Config size: 100,993,024 total parameters, 100,993,024 architecturally active parameters
# INFO - step: 6800  loss:  2.42983  grad_norm:  1.2069  memory: 30.31GiB(38.25%)  tps: 98,837  tflops: 89.66  mfu: 28.74%
# 60 minutes on A100, not bad
uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe cifar10_large \
    --output-dir ./outputs/large


# checkpointing and sampling during validation now works
uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe cifar10_medium \
    --steps 1000 \
    --output-dir ./outputs/checkpoint_test \
    --checkpoint-interval 100 \
    --resume \
    --resume-step 500

# Data Parallel training on a single node
# Replicated DP
torchrun --standalone --nproc_per_node=2 \
    -m src.titan.train \
    --recipe cifar10_medium \
    --dp-replicate 2 \
    --dp-shard 1 \
    --output-dir outputs/debug_dp2

# FSDP
torchrun --standalone --nproc_per_node=2 \
    -m src.titan.train \
    --recipe cifar10_medium \
    --dp-replicate 1 \
    --dp-shard 2 \
    --output-dir outputs/debug_fsdp2
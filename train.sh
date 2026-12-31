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
uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe cifar10_large \
    --output-dir ./outputs/large
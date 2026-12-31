# overfit on 8 images
uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe overfit \
    --output-dir ./outputs/overfit

# nice to have for profiling later
uv add jax 

uv run torchrun --standalone --nproc_per_node=1 \
    -m src.titan.train \
    --recipe overfit \
    --steps 10 \
    --output-dir ./outputs/overfit-smoke
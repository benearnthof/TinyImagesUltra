from src.utils.bytedataset import ByteImageDataset

ds = ByteImageDataset(dataset="cifar10", root="/root/TinyImagesUltra/data", download=True)



# python src/train.py \
#     --batch-size 32 \
#     --epochs 120 \
#     --attention flash --bf16 \
#     --eval \
#     --eval-interval 5000 \
#     --eval-batches 50 \
#     --eval-images 4 \
#     --checkpoint \
#     --checkpoint-interval 5000

import torch
device="cpu" # or "xpu" for XPU
def foo(x, y):
    a = torch.sin(x)
    b = torch.cos(x)
    return a + b

opt_foo1 = torch.compile(foo)
print(opt_foo1(torch.randn(10, 10).to(device), torch.randn(10, 10).to(device)))


# dataset should be able to handle imagenet64 now
config = ImageDatasetConfig(
    root="./data/imagenet64",
    dataset="imagenet64",
    split="train",
    order="pixel",
    download=False,
)

loader = build_dataloader(
    config,
    batch_size=4,
    num_workers=4,
)

# overfit on 8 images
# uv run torchrun --standalone --nproc_per_node=1 \
#     -m src.titan.train \
#     --recipe overfit \
#     --output-dir ./outputs/overfit
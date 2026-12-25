from src.utils.bytedataset import ByteImageDataset

ds = ByteImageDataset(dataset="cifar10", root="/root/TinyImagesUltra/data", download=True)



python src/train.py \
    --batch-size 8 \
    --epochs 10 \
    --eval \
    --eval-interval 1000 \
    --eval-batches 10 \
    --eval-images 4 \
    --temperature 0.9 \
    --top-k 50
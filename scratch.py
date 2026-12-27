from src.utils.bytedataset import ByteImageDataset

ds = ByteImageDataset(dataset="cifar10", root="/root/TinyImagesUltra/data", download=True)



python src/train.py \
    --batch-size 32 \
    --epochs 120 \
    --attention flash --bf16 \
    --eval \
    --eval-interval 5000 \
    --eval-batches 50 \
    --eval-images 4 \
    --checkpoint \
    --checkpoint-interval 5000
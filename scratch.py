from src.utils.bytedataset import ByteImageDataset

ds = ByteImageDataset(dataset="cifar10", root="/root/TinyImagesUltra/data", download=True)



# python src/train.py \
#     --batch-size 16 \
#     --epochs 100 \
#     --eval \
#     --eval-interval 2500 \
#     --eval-batches 50 \
#     --eval-images 4 \
#     --checkpoint \
#     --checkpoint-interval 2500
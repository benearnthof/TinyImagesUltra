# TinyImagesUltra
Ultra-Scale Training on Tiny-Ass Images

## Loading Images as Sequences of Bytes

```python
from torch.utils.data import DataLoader
from byte_images import ByteImageDataset, plot_samples

# `order` specifies if data is loaded pixel by pixel or channel by channel
ds = ByteImageDataset('./data', dataset='cifar10', split='train',
                      download=True, order='pixel')

loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

tokens, labels = next(iter(loader))  # [B, H*W*3], [B]; torch.long

fig, axes = plot_samples(tokens, height=32, width=32, order=ds.order,
                         labels=labels, class_names=ds.classes, ncols=4)

import matplotlib.pyplot as plt
plt.show()
```

Folder labels are sorted immediate subdirectory names, with nested images
inheriting that class; root-level images get -1. Folder mode does not infer
train/val splits: pass the desired split directory. ImageNet batch labels are
kept as stored (official files are 1-based); CIFAR labels are 0-based. Normalize
labels explicitly before training a class-conditioned model.

`encode_image` accepts PIL or HWC uint8 RGB arrays. `decode_image` returns an
HWC uint8 NumPy array. Pixel order is RGBRGB...; channel order is R...G...B....
Only byte values 0..255 are emitted; add BOS/EOS or other special tokens in a
separate training wrapper. Plotting expects raw byte tokens, not special tokens.
`plot_samples` accepts one sequence or a [B,L] batch and returns a figure and
2D axes array; pass `save_path` to save a figure, and close it after logging.

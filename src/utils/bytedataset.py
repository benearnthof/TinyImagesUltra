"""
Byte-level RGB image datasets and visualization.
All token sequences are 1-D torch.long tensors, values 0..255.
"""

from pathlib import Path
import bisect
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps


def encode_image(image, order="pixel"):
    """HWC uint8 RGB array or PIL image -> 1-D byte-value token IDs."""
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError('Expected HWC uint8 RGB image')
    if order == 'channel':
        a = a.transpose(2, 0, 1)
    elif order != 'pixel':
        raise ValueError("order must be 'pixel' or 'channel'")
    return torch.from_numpy(a.copy().reshape(-1)).long()


def decode_image(tokens, height, width, order="pixel"):
    """1-D tokens -> HWC uint8 numpy array (no special tokens)."""
    t = torch.as_tensor(tokens).detach().cpu()
    if t.ndim != 1 or t.numel() != height * width * 3:
        raise ValueError('Expected exactly height * width * 3 tokens')
    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise ValueError('Expected integer token IDs')
    if t.numel() and (t.min() < 0 or t.max() > 255):
        raise ValueError('Byte tokens must be in [0, 255]')
    a = t.numpy().astype(np.uint8)
    if order == 'pixel':
        return a.reshape(height, width, 3)
    if order == 'channel':
        return a.reshape(3, height, width).transpose(1, 2, 0)
    raise ValueError("order must be 'pixel' or 'channel'")


class ByteImageDataset(Dataset):
    """Image files, CIFAR-10, or official downsampled ImageNet batch files.

    Returns (tokens, label); unlabeled images have label -1. Class folders are
    immediate subdirectories of root; nested files inherit that top-level class.
    For ImageNet batches, labels are kept as stored (official files are 1-based).
    """
    EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}

    def __init__(self, root, dataset='folder', split='train', size=None,
                 order='pixel', download=False):
        self.root = Path(root)
        if order not in ('pixel', 'channel'):
            raise ValueError('Invalid order')
        self.order = order
        self.dataset = dataset
        self.classes = []
        self.size = (size, size) if isinstance(size, int) else size  # (H, W)
        if self.size is not None and (len(self.size) != 2 or min(self.size) <= 0):
            raise ValueError('size must be positive int or (height, width)')
        self.samples = []
        self.cifar = None
        self.batches = []
        self.ends = []
        self._cached_path = None
        self._cached_batch = None
        if dataset == 'cifar10':
            from torchvision.datasets import CIFAR10
            if split not in ('train', 'test'):
                raise ValueError('CIFAR-10 split must be train or test')
            self.cifar = CIFAR10(str(root), train=split == 'train', download=download)
            self.classes = self.cifar.classes
            self.size = self.size or (32, 32)
        elif dataset == 'imagenet64' and self._batch_files(split):
            if split not in ('train', 'val'):
                raise ValueError('ImageNet split must be train or val')
            self.size = self.size or (64, 64)
            if self.size != (64, 64):
                raise ValueError('ImageNet64 batch files require size 64')
            for path in self._batch_files(split):
                # Official files are trusted Python pickles, not arbitrary images.
                with path.open('rb') as f:
                    batch = pickle.load(f, encoding='bytes')
                data, labels = self._unpack(batch)
                if data.ndim != 2 or data.shape[1] != 3 * 64 * 64 or len(data) != len(labels):
                    raise ValueError(f'Invalid ImageNet64 batch: {path}')
                self.batches.append(path)
                self.ends.append((self.ends[-1] if self.ends else 0) + len(labels))
            del batch, data, labels
        elif dataset in ('folder', 'imagenet64'):
            if not self.root.is_dir():
                raise FileNotFoundError(self.root)
            dirs = sorted(p for p in self.root.iterdir() if p.is_dir())
            self.classes = [p.name for p in dirs]
            for p in sorted(self.root.rglob('*')):
                if p.is_file() and p.suffix.lower() in self.EXTENSIONS:
                    parts = p.relative_to(self.root).parts
                    label = self.classes.index(parts[0]) if len(parts) > 1 else -1
                    self.samples.append((p, label))
            if not self.samples:
                raise FileNotFoundError(f'No images found in {root}')
            if dataset == 'imagenet64':
                self.size = self.size or (64, 64)
        else:
            raise ValueError('dataset must be folder, cifar10, or imagenet64')

    def _batch_files(self, split):
        if not self.root.is_dir():
            return []
        pattern = {'train': 'train_data_batch_*', 'val': 'val_data'}.get(split)
        if not pattern:
            return []
        def key(p):
            tail = p.name.rsplit('_', 1)[-1]
            return (int(tail) if tail.isdigit() else 0, p.name)
        return sorted((p for p in self.root.glob(pattern) if p.is_file()), key=key)

    @staticmethod
    def _unpack(batch):
        data = batch.get(b'data', batch.get('data'))
        labels = batch.get(b'labels', batch.get('labels'))
        if data is None or labels is None:
            raise ValueError('Batch must contain data and labels')
        return np.asarray(data), np.asarray(labels)

    def __len__(self):
        if self.cifar is not None:
            return len(self.cifar)
        if self.ends:
            return self.ends[-1]
        return len(self.samples)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.cifar is not None:
            image, label = self.cifar[index]
        elif self.batches:
            b = bisect.bisect_right(self.ends, index)
            path = self.batches[b]
            if path != self._cached_path:
                with path.open('rb') as f:
                    self._cached_batch = self._unpack(pickle.load(f, encoding='bytes'))
                self._cached_path = path
            data, labels = self._cached_batch
            j = index - (self.ends[b-1] if b else 0)
            image = Image.fromarray(data[j].reshape(3, 64, 64).transpose(1, 2, 0))
            label = int(labels[j])
        else:
            path, label = self.samples[index]
            with Image.open(path) as f:
                image = ImageOps.exif_transpose(f).convert('RGB')
        if self.size is not None:
            h, w = self.size
            if image.size != (w, h):
                image = image.resize((w, h), Image.Resampling.BICUBIC)
        return encode_image(image, self.order), int(label)


def plot_samples(tokens, height, width, order='pixel', labels=None, class_names=None,
                 ncols=4, max_samples=16, figsize=None, save_path=None):
    """Plot a batch [B,L] (or one [L]); returns (fig, axes). No implicit show()."""
    import matplotlib.pyplot as plt
    t = torch.as_tensor(tokens).detach().cpu()
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if t.ndim != 2 or len(t) == 0 or ncols < 1 or max_samples < 1:
        raise ValueError('Expected nonempty [B,L], positive ncols and max_samples')
    n = min(len(t), max_samples)
    cols = min(ncols, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=figsize or (2.5*cols, 2.5*rows))
    for i, ax in enumerate(axes.flat):
        ax.axis('off')
        if i >= n:
            continue
        ax.imshow(decode_image(t[i], height, width, order))
        if labels is not None:
            label = int(labels[i])
            if label >= 0:
                name = class_names[label] if class_names is not None and label < len(class_names) else str(label)
                ax.set_title(name)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches='tight')
    return fig, axes

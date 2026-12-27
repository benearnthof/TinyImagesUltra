from pathlib import Path
import tarfile

import gdown
from torchvision.datasets import CIFAR10
from torchvision.datasets.utils import check_integrity


ROOT = Path("data")
ARCHIVE = ROOT / CIFAR10.filename

FILE_ID = "1EJ8t6XFiS4Kq0cF2W84RaKNcKcu3VaHs"


def download_cifar10():
    ROOT.mkdir(parents=True, exist_ok=True)

    # Skip if the dataset is already available.
    try:
        CIFAR10(root=str(ROOT), train=True, download=False)
        CIFAR10(root=str(ROOT), train=False, download=False)
        print("CIFAR-10 already available.")
        return
    except RuntimeError:
        pass

    # Download the archive if missing or corrupted.
    if not check_integrity(str(ARCHIVE), CIFAR10.tgz_md5):
        print("Downloading CIFAR-10 from Google Drive...")

        gdown.download(
            id=FILE_ID,
            output=str(ARCHIVE),
            quiet=False,
        )

    # Verify the archive before extraction.
    if not check_integrity(str(ARCHIVE), CIFAR10.tgz_md5):
        raise RuntimeError("CIFAR-10 archive failed integrity check.")

    print("Extracting CIFAR-10...")

    with tarfile.open(ARCHIVE, "r:gz") as tar:
        tar.extractall(ROOT, filter="data")

    # Verify the extracted dataset.
    CIFAR10(root=str(ROOT), train=True, download=False)
    CIFAR10(root=str(ROOT), train=False, download=False)

    print("CIFAR-10 successfully prepared.")


if __name__ == "__main__":
    download_cifar10()
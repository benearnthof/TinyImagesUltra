import numpy as np
import pytest
from PIL import Image
from utils.bytedataset import encode_image, decode_image, ByteImageDataset, plot_samples

@pytest.mark.parametrize('order', ['pixel', 'channel'])
def test_roundtrip(order):
    a = np.arange(4*5*3, dtype=np.uint8).reshape(4,5,3)
    t = encode_image(a, order)
    np.testing.assert_array_equal(decode_image(t, 4, 5, order), a)
    expected = a.reshape(-1) if order == 'pixel' else a.transpose(2,0,1).reshape(-1)
    np.testing.assert_array_equal(t.numpy(), expected)

def test_folder(tmp_path):
    (tmp_path/'tabby').mkdir()
    Image.new('RGB', (5,4), (1,2,3)).save(tmp_path/'tabby'/'a.png')
    ds = ByteImageDataset(tmp_path, size=(4,5), order='channel')
    t, y = ds[0]
    assert ds.classes == ['tabby'] and y == 0
    assert t.tolist() == [1]*20 + [2]*20 + [3]*20
    fig, axes = plot_samples(t, 4, 5, 'channel', labels=[y], class_names=ds.classes)
    assert axes.shape == (1,1)
    import matplotlib.pyplot as plt
    plt.close(fig)

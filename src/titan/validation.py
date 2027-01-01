"""
Image validation for TinyImagesUltra.

Validation uses teacher-forced autoregressive cross-entropy
through TorchTitan's native distributed validator.

Qualitative image generation is deliberately excluded from
the training loop and will be implemented as a separate
checkpoint-based inference workflow.
"""

from torchtitan.components.validator import Validator


class ImageValidator(Validator):
    """
    Native TorchTitan validation for byte-serialized images.

    The image dataloader provides shifted input and target
    sequences, so no additional validation logic is required.
    """

    pass

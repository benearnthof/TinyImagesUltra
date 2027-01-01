"""
Image validation for TinyImagesUltra.

Extends TorchTitan's native validator with qualitative
autoregressive image completion.
"""

from dataclasses import dataclass

import torch

from torchtitan.components.validator import Validator

from src.utils.bytedataset import ByteImageDataset
from src.utils.evaluation import save_completion_grid

from .dataset import ImageSpec
from .sampling import generate_completion


class ImageValidator(Validator):

    @dataclass(kw_only=True, slots=True)
    class Config(Validator.Config):
        image_spec: ImageSpec

        root: str = "./data"
        dataset: str = "cifar10"
        split: str = "test"
        download: bool = True

        num_images: int = 4
        sample_freq: int = 250

        temperature: float = 1.0
        top_k: int | None = 50

        sample_dir: str = "./outputs/titan/samples"

        def __post_init__(self):
            Validator.Config.__post_init__(self)

            if self.num_images < 1:
                raise ValueError("num_images must be positive")

            if self.sample_freq < 1:
                raise ValueError("sample_freq must be positive")

            if self.temperature < 0:
                raise ValueError("temperature must be nonnegative")

            if self.top_k is not None and self.top_k < 1:
                raise ValueError("top_k must be positive")

            if self.image_spec.order != "pixel":
                raise ValueError(
                    "Top-half completion requires pixel order"
                )

    def __init__(self, config: Config, **kwargs):
        super().__init__(config, **kwargs)

        self.image_spec = config.image_spec
        self.sample_tokens = None

    def _load_sample_images(self) -> torch.Tensor:
        """
        Load a fixed set of complete images.

        The first num_images examples are reused at every
        sampling event to make progress directly comparable.
        """

        if self.sample_tokens is not None:
            return self.sample_tokens

        config = self.config
        spec = self.image_spec

        dataset = ByteImageDataset(
            root=config.root,
            dataset=config.dataset,
            split=config.split,
            order=spec.order,
            download=config.download,
        )

        if len(dataset) < config.num_images:
            raise ValueError(
                "Sampling dataset contains fewer images "
                "than requested"
            )

        images = []

        for index in range(config.num_images):
            tokens, _ = dataset[index]

            if tokens.numel() != spec.num_tokens:
                raise ValueError(
                    f"Expected {spec.num_tokens} tokens, "
                    f"got {tokens.numel()}"
                )

            images.append(tokens)

        self.sample_tokens = torch.stack(images)

        return self.sample_tokens

    @torch.inference_mode()
    def sample_images(
        self,
        model_parts,
        step: int,
    ) -> None:
        """
        Generate completions for the fixed test images.

        Initially restricted to single-GPU training.
        """

        if len(model_parts) != 1:
            raise RuntimeError(
                "Image sampling currently requires one model part"
            )

        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() != 1
        ):
            raise RuntimeError(
                "Image sampling currently supports single-GPU "
                "training only"
            )

        model = model_parts[0]
        device = next(model.parameters()).device

        spec = self.image_spec
        config = self.config

        tokens = self._load_sample_images().to(device)

        prefix_len = (
            (spec.height // 2)
            * spec.width
            * spec.channels
        )

        if prefix_len < 1:
            raise ValueError("Image must have at least two rows")

        prefix = tokens[:, :prefix_len]

        # Preserve the training modes of all submodules.
        modes = [
            (module, module.training)
            for module in model.modules()
        ]

        # Preserve the CPU and CUDA RNG states so that
        # qualitative sampling does not affect training.
        cuda_devices = (
            [device.index]
            if device.type == "cuda"
            else []
        )

        try:
            model.eval()

            with torch.random.fork_rng(devices=cuda_devices):

                generated = generate_completion(
                    model=model,
                    prefix=prefix,
                    total_length=spec.num_tokens,
                    temperature=config.temperature,
                    top_k=config.top_k,
                )

            save_completion_grid(
                tokens=tokens,
                generated=generated,
                config=spec,
                step=step,
                output_dir=config.sample_dir,
            )

        finally:
            for module, training in modes:
                module.training = training

    def validate(
        self,
        model_parts,
        step: int,
    ) -> None:
        """
        Run native validation, followed by optional sampling.
        """

        # Native teacher-forced validation.
        super().validate(model_parts, step)

        # Qualitative autoregressive evaluation.
        if step % self.config.sample_freq == 0:
            self.sample_images(
                model_parts=model_parts,
                step=step,
            )

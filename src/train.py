import argparse
import math
import random
import time

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Sampler

from model import ImageTransformer, TransformerConfig

from utils.bytedataset import ByteImageDataset

from utils.evaluation import (
    evaluate,
    render_completions,
)

from utils.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    restore_rng_state,
)


class EpochSampler(Sampler):
    """Reproducible shuffled sample order for each epoch."""

    def __init__(self, dataset, seed=42):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        indices = torch.randperm(
            len(self.dataset),
            generator=generator,
        )

        return iter(indices.tolist())

    def __len__(self):
        return len(self.dataset)


def parse_args():
    parser = argparse.ArgumentParser()

    # Training
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--attention", choices=("manual", "sdpa", "flash"), default=None,
                        help="Attention backend; default manual for new runs.")
    parser.add_argument("--bf16", action="store_true", help="CUDA BF16 autocast.")
    parser.add_argument("--benchmark", action="store_true",
                        help="Benchmark real training steps, then exit (no evaluation/checkpoints).")
    parser.add_argument("--benchmark-warmup", type=int, default=20)
    parser.add_argument("--benchmark-steps", type=int, default=100)

    # Evaluation
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--eval-images", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/eval")

    parser.add_argument(
        "--no-kv-cache",
        action="store_true",
        help="Disable KV caching during image generation.",
    )

    # Checkpointing
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        help="Enable periodic checkpointing.",
    )

    parser.add_argument(
        "--checkpoint-path",
        default="checkpoints/last.pt",
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="PATH",
        help="Resume training from a checkpoint.",
    )

    args = parser.parse_args()

    for name in (
        "batch_size",
        "epochs",
        "log_interval",
        "eval_interval",
        "eval_batches",
        "eval_images",
        "checkpoint_interval",
        "benchmark_steps",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    if args.benchmark_warmup < 0 or args.num_workers < 0:
        parser.error("warmup and num-workers must be nonnegative")
    if args.benchmark and (args.overfit or args.resume):
        parser.error("--benchmark cannot be combined with --overfit or --resume")
    return args


def train_step(model, tokens, optimizer, device, bf16=False, collect_metrics=True):
    tokens = tokens.to(device, non_blocking=True)

    x = tokens[:, :-1]
    y = tokens[:, 1:]

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
        )

    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

    if not collect_metrics:
        return None

    with torch.no_grad():
        accuracy = (
            logits.argmax(dim=-1) == y
        ).float().mean()

    return loss.item(), accuracy.item(), grad_norm.item()



def benchmark(model, loader, sampler, optimizer, device, args):
    """Time end-to-end training, including data loading and host-to-device copies."""
    epoch = 0

    def batches():
        nonlocal epoch
        while True:
            sampler.set_epoch(epoch)
            yield from loader
            epoch += 1

    if len(loader) == 0:
        raise ValueError("Benchmark requires at least one full batch")
    iterator = iter(batches())
    for _ in range(args.benchmark_warmup):
        tokens, _ = next(iterator)
        train_step(model, tokens, optimizer, device, args.bf16, collect_metrics=False)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    token_count = 0
    for _ in range(args.benchmark_steps):
        tokens, _ = next(iterator)
        # One target per token except the first byte of each image.
        token_count += tokens.shape[0] * (tokens.shape[1] - 1)
        train_step(model, tokens, optimizer, device, args.bf16, collect_metrics=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    print(f"Benchmark: {args.benchmark_steps} steps in {elapsed:.3f}s "
          f"(warmup: {args.benchmark_warmup} steps)")
    print(f"Steps/s: {args.benchmark_steps / elapsed:.3f} | "
          f"Mean step: {1000 * elapsed / args.benchmark_steps:.2f} ms | "
          f"Target tokens/s: {token_count / elapsed:,.0f}")
    if device.type == "cuda":
        gib = 1024 ** 3
        print(f"Peak CUDA allocated: {torch.cuda.max_memory_allocated(device) / gib:.3f} GiB | "
              f"Peak CUDA reserved: {torch.cuda.max_memory_reserved(device) / gib:.3f} GiB")


def run_evaluation(
    model,
    test_loader,
    config,
    args,
    device,
    global_step,
):
    print(f"\n--- Evaluation at step {global_step} ---")

    test_loss, test_accuracy = evaluate(
        model=model,
        dataloader=test_loader,
        device=device,
        max_batches=args.eval_batches,
    )

    bpd = test_loss / math.log(2)

    print(
        f"Test loss: {test_loss:.4f} | "
        f"BPD: {bpd:.4f} | "
        f"Accuracy: {test_accuracy:.2%}"
    )

    tokens, _ = next(iter(test_loader))

    path = render_completions(
        model=model,
        tokens=tokens,
        config=config,
        device=device,
        step=global_step,
        output_dir=args.output_dir,
        num_images=args.eval_images,
        temperature=args.temperature,
        top_k=args.top_k,
        use_cache=not args.no_kv_cache,
    )

    print(f"Saved completions: {path}")
    print("--- Evaluation complete ---\n")


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = None

    # Initialize or restore the architecture.
    if args.resume:
        model, config, checkpoint = load_checkpoint(
            args.resume,
            device,
        )
    else:
        config = TransformerConfig(order="pixel", attention_backend=args.attention or "manual")
        model = ImageTransformer(config).to(device)

    if args.attention is not None and config.attention_backend != args.attention:
        raise ValueError("Requested attention backend differs from checkpoint")
    if args.bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires a CUDA device with BF16 support")
    if config.attention_backend == "flash" and (device.type != "cuda" or not args.bf16):
        raise ValueError("--attention flash requires CUDA and --bf16")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    start_epoch = 1
    start_batch = 0
    global_step = 0

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])

        start_epoch = checkpoint["epoch"]
        start_batch = checkpoint["batch_idx"]
        global_step = checkpoint["global_step"]

        restore_rng_state(checkpoint)

        # Preserve the original shuffle order.
        args.seed = checkpoint["args"]["seed"]

        args.checkpoint = True

    model.train()

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Attention: {config.attention_backend} | BF16: {args.bf16}")
    print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
    print(f"Overfit mode: {args.overfit}")
    print(f"Evaluation: {args.eval}")
    print(f"KV cache: {not args.no_kv_cache}")
    print(f"Checkpointing: {args.checkpoint}")
    print(f"Resume: {args.resume}")
    print()

    train_dataset = ByteImageDataset(
        root="data",
        dataset="cifar10",
        size=32,
        order=config.order,
        split="train",
        download=True,
    )

    sampler = EpochSampler(
        train_dataset,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    if args.benchmark:
        benchmark(model, train_loader, sampler, optimizer, device, args)
        return

    # Single-batch sanity check.
    if args.overfit:
        tokens, _ = next(iter(train_loader))

        for step in range(1, 51):
            loss, accuracy, grad_norm = train_step(
                model, tokens, optimizer, device, args.bf16
            )

            print(
                f"Step {step:03d} | "
                f"Loss: {loss:.4f} | "
                f"Accuracy: {accuracy:.2%} | "
                f"Grad norm: {grad_norm:.4f}"
            )

        return

    # Only construct the test dataset if evaluation is enabled.
    test_loader = None

    if args.eval:
        test_dataset = ByteImageDataset(
            root="data",
            dataset="cifar10",
            size=32,
            order=config.order,
            split="test",
            download=True,
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )

    # A checkpoint may have been saved after the last batch
    # of an epoch.
    if start_batch == len(train_loader):
        start_epoch += 1
        start_batch = 0

    if start_batch > len(train_loader):
        raise ValueError(
            "Checkpoint batch position exceeds current epoch length. "
            "Resume with the original batch size."
        )

    last_epoch = start_epoch
    last_batch = start_batch

    for epoch in range(start_epoch, args.epochs + 1):
        sampler.set_epoch(epoch)

        for batch_idx, (tokens, _) in enumerate(
            train_loader, start=1
        ):
            if epoch == start_epoch and batch_idx <= start_batch:
                continue

            global_step += 1

            loss, accuracy, grad_norm = train_step(
                model,
                tokens,
                optimizer,
                device,
                args.bf16,
            )

            last_epoch = epoch
            last_batch = batch_idx

            if global_step % args.log_interval == 0:
                bpd = loss / math.log(2)

                print(
                    f"Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"Batch {batch_idx:04d}/{len(train_loader):04d} | "
                    f"Step {global_step} | "
                    f"Loss: {loss:.4f} | "
                    f"BPD: {bpd:.4f} | "
                    f"Accuracy: {accuracy:.2%} | "
                    f"Grad norm: {grad_norm:.4f}"
                )

            if (
                args.checkpoint
                and global_step % args.checkpoint_interval == 0
            ):
                save_checkpoint(
                    path=args.checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    epoch=epoch,
                    batch_idx=batch_idx,
                    global_step=global_step,
                    args=args,
                )

            if args.eval and global_step % args.eval_interval == 0:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                    run_evaluation(
                        model,
                        test_loader,
                        config,
                        args,
                        device,
                        global_step,
                    )

        print(f"\nEpoch {epoch:02d} complete\n")

    # Save the final state as well.
    if args.checkpoint:
        save_checkpoint(
            path=args.checkpoint_path,
            model=model,
            optimizer=optimizer,
            config=config,
            epoch=last_epoch,
            batch_idx=last_batch,
            global_step=global_step,
            args=args,
        )


if __name__ == "__main__":
    main()
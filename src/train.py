import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import ImageTransformer, TransformerConfig
from utils.bytedataset import ByteImageDataset
from utils.evaluation import evaluate, render_completions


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

    # Evaluation
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--eval-images", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/eval")

    return parser.parse_args()


def train_step(model, tokens, optimizer, device):
    tokens = tokens.to(device)

    x = tokens[:, :-1]
    y = tokens[:, 1:]

    optimizer.zero_grad(set_to_none=True)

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

    with torch.no_grad():
        accuracy = (logits.argmax(dim=-1) == y).float().mean()

    return loss.item(), accuracy.item(), grad_norm.item()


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

    print(
        f"Test loss: {test_loss:.4f} | "
        f"Test accuracy: {test_accuracy:.2%}"
    )

    # Use the same test images at every evaluation.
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
    )

    print(f"Saved completions: {path}")
    print("--- Evaluation complete ---\n")


def main():
    args = parse_args()

    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    config = TransformerConfig(order="pixel")

    model = ImageTransformer(config).to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    print(f"Device: {device}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Overfit mode: {args.overfit}")
    print(f"Evaluation: {args.eval}")
    print()

    train_dataset = ByteImageDataset(
        root="data",
        dataset="cifar10",
        size=32,
        order=config.order,
        split="train",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    # Single-batch overfitting sanity check.
    if args.overfit:
        tokens, _ = next(iter(train_loader))

        for step in range(1, 51):
            loss, accuracy, grad_norm = train_step(
                model, tokens, optimizer, device
            )

            print(
                f"Step {step:03d} | "
                f"Loss: {loss:.4f} | "
                f"Accuracy: {accuracy:.2%} | "
                f"Grad norm: {grad_norm:.4f}"
            )

        return

    # Held-out test dataset.
    test_dataset = ByteImageDataset(
        root="data",
        dataset="cifar10",
        size=32,
        order=config.order,
        split="test",
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    global_step = 0

    for epoch in range(1, args.epochs + 1):
        for batch_idx, (tokens, _) in enumerate(
            train_loader, start=1
        ):
            global_step += 1

            loss, accuracy, grad_norm = train_step(
                model, tokens, optimizer, device
            )

            if global_step % args.log_interval == 0:
                print(
                    f"Epoch {epoch:02d}/{args.epochs:02d} | "
                    f"Batch {batch_idx:04d}/{len(train_loader):04d} | "
                    f"Loss: {loss:.4f} | "
                    f"Accuracy: {accuracy:.2%} | "
                    f"Grad norm: {grad_norm:.4f}"
                )

            if args.eval and global_step % args.eval_interval == 0:
                run_evaluation(
                    model,
                    test_loader,
                    config,
                    args,
                    device,
                    global_step,
                )

        print(f"\nEpoch {epoch:02d} complete\n")

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config,
            "epoch": args.epochs,
            "global_step": global_step,
        },
        "checkpoint.pt",
    )


if __name__ == "__main__":
    main()
"""Train the tiny NEXORA character-level Transformer on data/train.txt."""
import argparse
import json
from pathlib import Path
import torch
from model import TinyLanguageModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=96)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    data_path = Path("data/train.txt")
    if not data_path.exists() or not data_path.read_text(encoding="utf-8").strip():
        raise SystemExit("Add a UTF-8 text corpus to data/train.txt before training.")
    text = data_path.read_text(encoding="utf-8")
    chars = sorted(set(text))
    if len(text) < args.block_size + 2:
        raise SystemExit("Training corpus is too small for the selected block size.")
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encoded = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split = int(0.9 * len(encoded))
    train_data, val_data = encoded[:split], encoded[split:]
    if len(val_data) < args.block_size + 1:
        raise SystemExit("Add more text; the validation split is too small.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    model = TinyLanguageModel(len(chars), block_size=args.block_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    def batch(source):
        starts = torch.randint(len(source) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([source[i:i + args.block_size] for i in starts])
        y = torch.stack([source[i + 1:i + args.block_size + 1] for i in starts])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate():
        model.eval()
        values = []
        for source in (train_data, val_data):
            losses = []
            for _ in range(10):
                x, y = batch(source)
                _, loss = model(x, y)
                losses.append(loss.item())
            values.append(sum(losses) / len(losses))
        model.train()
        return values

    for step in range(args.steps):
        if step % args.eval_interval == 0 or step == args.steps - 1:
            train_loss, val_loss = evaluate()
            print(f"step {step}: train={train_loss:.4f}, validation={val_loss:.4f}")
        x, y = batch(train_data)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "stoi": stoi, "itos": itos,
                "config": {"vocab_size": len(chars), "block_size": args.block_size}},
               "checkpoints/nexora-tiny.pt")
    Path("checkpoints/metrics.json").write_text(
        json.dumps({"steps": args.steps, "device": device, "train_chars": len(train_data),
                    "validation_chars": len(val_data)}, indent=2), encoding="utf-8")
    print("Saved checkpoints/nexora-tiny.pt")


if __name__ == "__main__":
    main()

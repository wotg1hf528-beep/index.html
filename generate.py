"""Generate text from a trained NEXORA checkpoint."""
import argparse
import torch
from model import TinyLanguageModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="مرحبا")
    parser.add_argument("--tokens", type=int, default=200)
    args = parser.parse_args()
    checkpoint = torch.load("checkpoints/nexora-tiny.pt", map_location="cpu", weights_only=False)
    stoi, itos = checkpoint["stoi"], checkpoint["itos"]
    unknown = [ch for ch in args.prompt if ch not in stoi]
    if unknown:
        raise SystemExit("Prompt contains characters not present in the training vocabulary. Add broader training text and retrain.")
    config = checkpoint["config"]
    model = TinyLanguageModel(**config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    prompt = torch.tensor([[stoi[ch] for ch in args.prompt]], dtype=torch.long)
    output = model.generate(prompt, max_new_tokens=args.tokens)
    print("".join(itos[int(i)] for i in output[0]))


if __name__ == "__main__":
    main()

# NEXORA AI

NEXORA AI is an educational from-scratch language-model project. The first milestone is a small decoder-only Transformer trained on a curated text corpus. It is **not** a ChatGPT-scale model and the website chat stays disabled until a trained model and safe inference service exist.

## Project layout
- `index.html`: Arabic project landing page (static Vercel deployment).
- `model.py`: small causal Transformer implementation in PyTorch.
- `train.py`: training loop for a character-level prototype.
- `generate.py`: text generation from a saved checkpoint.
- `data/train.txt`: add a legally usable, high-quality text corpus here (not committed).

## Local setup
Python 3.10+ is recommended. A CPU can run a tiny experiment, but training is slow and output quality will be limited. An 8 GB RAM laptop should start with the small defaults in `train.py`.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# Linux/macOS:
source .venv/bin/activate
pip install -r requirements.txt
```

Place plain UTF-8 training text in `data/train.txt`, then run:

```bash
python train.py
python generate.py --prompt "مرحبا"
```

## Important limitations
- The initial model is a tiny character-level research prototype, not a production assistant.
- It learns patterns from the training corpus; it does not automatically gain factual knowledge or reliable reasoning.
- Do not train on private conversations, personal data, copyrighted material without permission, or untrusted scraped dumps.
- Evaluate on held-out text before changing model size. Keep a backup of checkpoints.
- The web interface is intentionally non-interactive until inference is implemented and deployed safely.

## Milestones
1. Reproducible tiny model and training pipeline.
2. Curated Arabic/English corpus, tokenizer improvements, validation metrics.
3. Better architecture and instruction-tuning experiments.
4. Inference API, moderation, rate limits, and website integration.

"""
Laboratory work: decoder-only GPT for TinyStories.

The implementation intentionally avoids torch.nn.Transformer and builds the
decoder from embeddings, causal self-attention, feed-forward layers and layer
normalization.
"""

from __future__ import annotations

import argparse
import math
import random
import re
import ssl
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


TRAIN_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
VALID_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
STORY_SEPARATOR = "<|endoftext|>"
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


FALLBACK_TRAIN = f"""
Once upon a time, there was a little girl named Lily. She loved to draw with her
red crayon. One day she drew a house, a tree, and a tiny cat. Her mom smiled and
put the picture on the wall.
{STORY_SEPARATOR}
Tom had a small blue ball. He kicked it in the yard and it rolled under a chair.
Tom looked and looked until his dog Max found it. Tom said, "Thank you, Max!"
{STORY_SEPARATOR}
Mia wanted to bake a cake. She mixed flour, milk, and eggs with her dad. The cake
was warm and sweet. Mia shared a piece with her friend.
{STORY_SEPARATOR}
Ben saw a yellow bird near the window. The bird sang a happy song. Ben opened the
window a little and listened quietly until the bird flew away.
{STORY_SEPARATOR}
Anna found a tiny seed. She put it in the soil and gave it water every morning.
Soon a green sprout came up, and Anna clapped her hands.
"""

FALLBACK_VALID = f"""
Sam had a toy train. He pushed it along the floor and made a soft choo-choo sound.
His sister helped build a bridge from blocks.
{STORY_SEPARATOR}
Nina wore her warm hat to the park. She saw leaves falling from the trees and
picked the prettiest one for her teacher.
{STORY_SEPARATOR}
Jack found a shiny key on the table. He asked his mom what it opened. Mom smiled
and showed him a little wooden box.
"""


@dataclass(frozen=True)
class StoryExample:
    prefix: str
    continuation: str
    full_text: str


class CharTokenizer:
    """Simple character tokenizer with explicit special token ids."""

    def __init__(self, texts: Iterable[str], min_frequency: int = 1) -> None:
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(text)

        chars = sorted(ch for ch, count in counts.items() if count >= min_frequency)
        self.itos = SPECIAL_TOKENS + chars
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}

        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]
        self.unk_id = self.stoi["<UNK>"]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.stoi.get(ch, self.unk_id) for ch in text)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        pieces: list[str] = []
        for idx in ids:
            if idx in (self.pad_id, self.bos_id):
                continue
            if idx == self.eos_id:
                break
            token = self.itos[int(idx)]
            if token == "<UNK>":
                pieces.append("?")
            else:
                pieces.append(token)
        return "".join(pieces)


class StoryDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, examples: list[StoryExample], tokenizer: CharTokenizer, block_size: int) -> None:
        self.pad_id = tokenizer.pad_id
        self.block_size = block_size
        self.sequences: list[list[int]] = []

        for example in examples:
            ids = tokenizer.encode(example.full_text, add_bos=True, add_eos=True)
            if len(ids) < 2:
                continue
            if len(ids) > block_size + 1:
                ids = ids[:block_size] + [tokenizer.eos_id]
            self.sequences.append(ids)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = self.sequences[idx]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        return x, y


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = min(max(x.numel() for x, _ in batch), block_size)
    xs = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), max_len), pad_id, dtype=torch.long)

    for row, (x, y) in enumerate(batch):
        length = min(x.numel(), max_len)
        xs[row, :length] = x[:length]
        ys[row, :length] = y[:length]

    return xs, ys


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :seq_len, :seq_len], float("-inf"))

        if key_padding_mask is not None:
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        attention = self.attn_dropout(attention)

        out = attention @ v
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        out = self.proj(out)
        return self.resid_dropout(out)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), key_padding_mask)
        x = x + self.mlp(self.ln_2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        pad_id: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.pad_id = pad_id

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_model, n_heads, block_size, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size={self.block_size}")

        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        x = self.dropout(x)

        key_padding_mask = idx.ne(self.pad_id)
        for block in self.blocks:
            x = block(x, key_padding_mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(batch_size * seq_len, -1),
                targets.reshape(batch_size * seq_len),
                ignore_index=self.pad_id,
            )
        return logits, loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def download_text_sample(url: str, output_path: Path, max_bytes: int) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and output_path.stat().st_size >= max_bytes:
        return output_path.read_text(encoding="utf-8", errors="ignore")

    headers = {
        "Range": f"bytes=0-{max_bytes - 1}",
        "User-Agent": "tiny-gpt-lab/1.0",
    }
    request = Request(url, headers=headers)

    try:
        with urlopen(request, timeout=40) as response:
            content = response.read(max_bytes)
    except ssl.SSLError:
        context = ssl._create_unverified_context()
        with urlopen(request, timeout=40, context=context) as response:
            content = response.read(max_bytes)

    output_path.write_bytes(content)
    return content.decode("utf-8", errors="ignore")


def load_split(
    url: str,
    path: Path,
    max_bytes: int,
    fallback_text: str,
    allow_download: bool,
) -> str:
    if not allow_download and path.exists():
        return path.read_text(encoding="utf-8", errors="ignore")
    if allow_download:
        try:
            return download_text_sample(url, path, max_bytes)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            print(f"Could not download {url}: {exc}. Using the embedded tiny sample instead.")
    return fallback_text


def split_stories(raw_text: str, max_stories: int | None) -> list[str]:
    stories = []
    for story in raw_text.split(STORY_SEPARATOR):
        story = re.sub(r"\s+", " ", story).strip()
        if len(story) >= 40:
            stories.append(story)
        if max_stories is not None and len(stories) >= max_stories:
            break
    return stories


def build_examples(stories: list[str], max_story_chars: int) -> list[StoryExample]:
    examples: list[StoryExample] = []
    for story in stories:
        story = story[:max_story_chars].strip()
        if len(story) < 40:
            continue
        split_at = max(1, len(story) // 2)
        examples.append(
            StoryExample(
                prefix=story[:split_at].strip(),
                continuation=story[split_at:].strip(),
                full_text=story,
            )
        )
    return examples


def make_dataloader(
    examples: list[StoryExample],
    tokenizer: CharTokenizer,
    block_size: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    dataset = StoryDataset(examples, tokenizer, block_size)
    if len(dataset) == 0:
        raise ValueError("No examples left after preprocessing")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_id, block_size),
    )


@torch.no_grad()
def evaluate(model: TinyGPT, loader: DataLoader[tuple[torch.Tensor, torch.Tensor]], device: torch.device) -> float:
    model.eval()
    losses = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        if loss is not None:
            losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def train(
    model: TinyGPT,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    valid_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    epochs: int,
    learning_rate: float,
    grad_clip: float,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        start_time = time.time()
        total_loss = 0.0

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Training loss was not computed")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += float(loss.item())

        train_loss = total_loss / max(1, len(train_loader))
        valid_loss = evaluate(model, valid_loader, device)
        elapsed = time.time() - start_time
        print(
            f"epoch {epoch:02d} | train loss {train_loss:.4f} | "
            f"valid loss {valid_loss:.4f} | {elapsed:.1f}s"
        )


@torch.no_grad()
def generate(
    model: TinyGPT,
    tokenizer: CharTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    model.eval()
    ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        context = ids[:, -model.block_size :]
        logits, _ = model(context)
        logits = logits[:, -1, :] / max(temperature, 1e-6)

        if top_k > 0:
            values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            threshold = values[:, [-1]]
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)

        if int(next_id.item()) == tokenizer.eos_id:
            break

    return tokenizer.decode(ids[0].tolist())


def prepare_data(args: argparse.Namespace) -> tuple[list[StoryExample], list[StoryExample], CharTokenizer]:
    data_dir = Path(args.data_dir)
    train_text = load_split(
        TRAIN_URL,
        data_dir / "TinyStories-train-sample.txt",
        args.train_bytes,
        FALLBACK_TRAIN,
        allow_download=not args.no_download,
    )
    valid_text = load_split(
        VALID_URL,
        data_dir / "TinyStories-valid-sample.txt",
        args.valid_bytes,
        FALLBACK_VALID,
        allow_download=not args.no_download,
    )

    train_stories = split_stories(train_text, args.max_train_stories)
    valid_stories = split_stories(valid_text, args.max_valid_stories)
    train_examples = build_examples(train_stories, args.max_story_chars)
    valid_examples = build_examples(valid_stories, args.max_story_chars)

    if not train_examples or not valid_examples:
        raise ValueError("Train and valid splits must both contain at least one story")

    tokenizer = CharTokenizer(example.full_text for example in train_examples)
    print(
        f"Loaded {len(train_examples)} train stories and {len(valid_examples)} valid stories. "
        f"Vocabulary size: {tokenizer.vocab_size} characters."
    )
    print("Each story is split into a prefix and a continuation for inference examples.")
    return train_examples, valid_examples, tokenizer


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def apply_quick_preset(args: argparse.Namespace) -> None:
    if not args.quick:
        return
    args.train_bytes = min(args.train_bytes, 350_000)
    args.valid_bytes = min(args.valid_bytes, 80_000)
    args.max_train_stories = min(args.max_train_stories, 128)
    args.max_valid_stories = min(args.max_valid_stories, 8)
    args.max_story_chars = min(args.max_story_chars, 240)
    args.block_size = min(args.block_size, 160)
    args.batch_size = min(args.batch_size, 16)
    args.epochs = min(args.epochs, 1)
    args.d_model = min(args.d_model, 64)
    args.n_layers = min(args.n_layers, 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small decoder-only GPT on TinyStories.")
    parser.add_argument("--data-dir", default="data", help="Directory for downloaded text samples.")
    parser.add_argument("--no-download", action="store_true", help="Use the embedded tiny sample only.")
    parser.add_argument("--train-bytes", type=int, default=3_000_000, help="Bytes to read from train split.")
    parser.add_argument("--valid-bytes", type=int, default=600_000, help="Bytes to read from valid split.")
    parser.add_argument("--max-train-stories", type=int, default=1500)
    parser.add_argument("--max-valid-stories", type=int, default=64)
    parser.add_argument("--max-story-chars", type=int, default=480)
    parser.add_argument("--block-size", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu' or 'cuda'.")
    parser.add_argument("--quick", action="store_true", help="Small settings for a fast smoke test.")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--out-dir", default="artifacts", help="Where to save the checkpoint.")
    parser.add_argument("--prompt", action="append", default=None, help="Custom prompt for generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    apply_quick_preset(args)
    set_seed(args.seed)
    device = resolve_device(args.device)

    train_examples, valid_examples, tokenizer = prepare_data(args)
    train_loader = make_dataloader(train_examples, tokenizer, args.block_size, args.batch_size, shuffle=True)
    valid_loader = make_dataloader(valid_examples, tokenizer, args.block_size, args.batch_size, shuffle=False)

    model = TinyGPT(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        pad_id=tokenizer.pad_id,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"Training on {device}. Model parameters: {parameters:,}")

    train(
        model,
        train_loader,
        valid_loader,
        device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        grad_clip=args.grad_clip,
    )

    print("\nInference on validation prefixes")
    for idx, example in enumerate(valid_examples[:3], start=1):
        prompt = example.prefix[:120]
        generated = generate(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"\nExample {idx}")
        print(f"Prompt: {prompt}")
        print(f"Target continuation: {example.continuation[:180]}")
        print(f"Generated: {generated}")

    custom_prompts = args.prompt or [
        "Once upon a time, Lily found a little",
        "Tom wanted to help his friend",
    ]
    print("\nCustom story generation")
    for prompt in custom_prompts:
        generated = generate(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"\nPrompt: {prompt}")
        print(generated)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "tiny_gpt_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": tokenizer.itos,
            "args": vars(args),
        },
        checkpoint_path,
    )
    print(f"\nSaved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()

"""Pinned, local-only BERT inference with a shared tokenization contract."""

import hashlib
from pathlib import Path
import tempfile
import urllib.request

from tokenizers import Tokenizer

FILES = ("model.safetensors", "tokenizer.json", "config.json")
L6 = "all-MiniLM-L6-v2"
L3 = "paraphrase-MiniLM-L3-v2"
PINS = {
    L6: (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    ),
    L3: (
        "4ca70771034acceecb2e72475f72050fcdde4ddc",
        "cf1e4e2d420c664973037c3c73125d7a8fc69952495093ef8f50596f8943a433",
        "a9576e4dadfe7f78f071a1c00ba6902cc83ec6ed7e9b590ee974950bd4d54393",
        "fc00f0ca1c3380f17937a4050908dd2cf743c36bebe437cf448b8aa4e7ddfe4d",
    ),
}


def digest(path: Path) -> str:
    """Hash a local artifact in bounded space."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(root: Path, model: str, download: bool = False) -> Tokenizer:
    """Verify all model bytes and return a tokenizer without silent truncation."""
    revision, *hashes = PINS[model]
    directory = root / model
    for name, expected in zip(FILES, hashes, strict=True):
        target = directory / name
        if not target.exists() and download:
            directory.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/sentence-transformers/{model}/resolve/{revision}/{name}"
            with tempfile.NamedTemporaryFile(dir=directory) as tmp:
                with urllib.request.urlopen(url, timeout=90) as response:
                    while data := response.read(1024 * 1024):
                        tmp.write(data)
                        if tmp.tell() > 100_000_000:
                            raise ValueError(f"Oversize {name}")
                tmp.flush()
                if digest(Path(tmp.name)) != expected:
                    raise ValueError(f"Bad download for {name}")
                target.hardlink_to(tmp.name)
        if digest(target) != expected:
            raise ValueError(f"Check local model file {name}")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


class Encoder:
    """One permanently resident encoder. The vector transfer synchronizes device work."""

    def __init__(self, root: Path, name: str, device: str):
        import json
        from safetensors.torch import load_file

        self.tokenizer = prepare(root, name)
        self.layers = json.loads((root / name / "config.json").read_bytes())[
            "num_hidden_layers"
        ]
        self.weights = load_file(root / name / "model.safetensors", device=device)
        self.device = device
        self.digest = PINS[name][1]
        self.weight_bytes = sum(
            p.numel() * p.element_size() for p in self.weights.values()
        )

    def encode(self, rows: list[list[int]]) -> list[list[float]]:
        """Run the pinned 12-head MiniLM encoders and normalize mean-pooled features."""
        import torch
        import torch.nn.functional as F

        w = self.weights

        def linear(x: torch.Tensor, name: str) -> torch.Tensor:
            return F.linear(x, w[name + ".weight"], w[name + ".bias"])

        def norm(x: torch.Tensor, name: str) -> torch.Tensor:
            return F.layer_norm(
                x, (384,), w[name + ".weight"], w[name + ".bias"], eps=1e-12
            )

        with torch.inference_mode():
            # Discrete shapes limit compilation churn on Metal.
            width = next(n for n in (16, 32, 64, 128) if n >= max(map(len, rows)))
            ids = torch.tensor(
                [r + [0] * (width - len(r)) for r in rows], device=self.device
            )
            valid = torch.tensor(
                [[True] * len(r) + [False] * (width - len(r)) for r in rows],
                device=self.device,
            )
            x = F.embedding(ids, w["embeddings.word_embeddings.weight"])
            x = x + w["embeddings.token_type_embeddings.weight"][0]
            x = norm(
                x + w["embeddings.position_embeddings.weight"][:width],
                "embeddings.LayerNorm",
            )
            for i in range(self.layers):
                prefix = f"encoder.layer.{i}."
                q, k, v = (
                    linear(x, prefix + "attention.self." + name)
                    .view(len(rows), width, 12, 32)
                    .transpose(1, 2)
                    for name in ("query", "key", "value")
                )
                context = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=valid[:, None, None, :]
                )
                heads = context.transpose(1, 2).reshape(len(rows), width, 384)
                x = norm(
                    x + linear(heads, prefix + "attention.output.dense"),
                    prefix + "attention.output.LayerNorm",
                )
                hidden = F.gelu(linear(x, prefix + "intermediate.dense"))
                x = norm(
                    x + linear(hidden, prefix + "output.dense"),
                    prefix + "output.LayerNorm",
                )
            pooled = (x * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(1, keepdim=True)
            return F.normalize(pooled, dim=1).cpu().tolist()

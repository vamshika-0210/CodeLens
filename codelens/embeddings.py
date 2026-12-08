"""Small local BGE adapter. Download once; inference never needs a remote API."""
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def download_model(destination: Path) -> None:
    from huggingface_hub import HfApi, snapshot_download
    revision = HfApi().model_info(MODEL_ID).sha
    snapshot_download(MODEL_ID, revision=revision, local_dir=destination,
                      allow_patterns=["*.json", "*.txt", "model.safetensors"],
                      ignore_patterns=["onnx/*", "openvino/*"])
    (destination / "codelens-model.json").write_text(json.dumps({
        "model_id": MODEL_ID, "revision": revision,
    }, indent=2), encoding="utf-8")


class LocalEmbedder:
    def __init__(self, model_dir: Path, cache_dir: Path):
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        self.metadata = json.loads((model_dir / "codelens-model.json").read_text(encoding="utf-8"))
        self.model = SentenceTransformer(str(model_dir.resolve()), device="cpu", local_files_only=True)
        self.tokenizer = self.model.tokenizer
        self.max_tokens = self.model.max_seq_length
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    def token_count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    def encode(self, texts: list[str], *, query: bool = False) -> np.ndarray:
        """Content-addressed cache includes model revision and query prefix.

        Explicitly reject long inputs instead of allowing encode's truncation.
        Vectors are unit-normalized, making dot products cosine similarities.
        """
        prepared = [QUERY_PREFIX + text if query else text for text in texts]
        paths, pending, missing = [], [], []
        for index, text in enumerate(prepared):
            count = self.token_count(text)
            if count > self.max_tokens:
                raise ValueError(f"Input {index} has {count} tokens; limit is {self.max_tokens}. No truncation allowed.")
            key = hashlib.sha256((json.dumps(self.metadata, sort_keys=True) + "\nnormalized-v1\n" + text).encode()).hexdigest()
            path = self.cache_dir / f"{key}.npy"
            paths.append(path)
            if not path.exists():
                pending.append(text)
                missing.append(path)
        if pending:
            print(f"Embedding {len(pending)} uncached texts locally...", flush=True)
            # Save each batch so an interrupted indexing run can resume.
            for offset in range(0, len(pending), 32):
                vectors = self.model.encode(pending[offset:offset+32], batch_size=32,
                                            normalize_embeddings=True, show_progress_bar=False,
                                            convert_to_numpy=True)
                for path, vector in zip(missing[offset:offset+32], vectors):
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.save(stream, vector.astype(np.float32), allow_pickle=False)
                    temporary.replace(path)
                if offset % 320 == 0 or offset + 32 >= len(pending):
                    print(f"  {min(offset+32, len(pending))}/{len(pending)}", flush=True)
        if not paths:
            return np.empty((0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)
        return np.stack([np.load(path, allow_pickle=False) for path in paths])

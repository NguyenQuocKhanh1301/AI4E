from __future__ import annotations

from typing import Any


def train_cross_encoder(
    pairs: list[dict[str, Any]],
    model_name: str,
    output_dir: str,
    epochs: int = 1,
    batch_size: int = 16,
) -> None:
    try:
        from sentence_transformers import CrossEncoder, InputExample
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("Install the training extra to train a cross encoder.") from exc
    examples = [InputExample(texts=[row["query"], row["document"]], label=float(row["label"])) for row in pairs]
    model = CrossEncoder(model_name, num_labels=1)
    model.fit(train_dataloader=DataLoader(examples, shuffle=True, batch_size=batch_size), epochs=epochs, output_path=output_dir)

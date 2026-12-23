import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from train import EMBEDDING_COLUMNS, EMBEDDING_PATH, read_dataset

DEFAULT_ESM_MODEL = "facebook/esm2_t33_650M_UR50D"


def encode_sequences(sequences, model_name=DEFAULT_ESM_MODEL, device=None):
    """Extract one mean-pooled final-layer ESM-2 vector per input sequence."""
    import torch
    from transformers import EsmForMaskedLM, EsmTokenizer

    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmForMaskedLM.from_pretrained(model_name)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    model.eval()

    embeddings = []
    with torch.inference_mode():
        for index, sequence in enumerate(sequences):
            if index % 100 == 0:
                print(f"Encoding sequence {index + 1}/{len(sequences)}...", flush=True)
            inputs = tokenizer(
                sequence, return_tensors="pt", truncation=True, max_length=1024
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            hidden = model(**inputs, output_hidden_states=True).hidden_states[-1]
            embedding = hidden.mean(dim=1).squeeze(0).cpu().numpy()
            embeddings.append(embedding)

    return np.stack(embeddings)


def main():
    parser = argparse.ArgumentParser(description="Generate the ESM-2 cache for the four-class dataset.")
    parser.add_argument("--esm-model", default=DEFAULT_ESM_MODEL, help="Hugging Face model ID or local directory.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    data = read_dataset()
    embeddings = encode_sequences(data["seq"].tolist(), args.esm_model, args.device)
    encoded = pd.DataFrame(embeddings, columns=EMBEDDING_COLUMNS)
    encoded["label"] = data["label"].to_numpy()
    with TemporaryDirectory(dir=EMBEDDING_PATH.parent) as temp:
        output = Path(temp) / EMBEDDING_PATH.name
        encoded.to_csv(output, index=False)
        output.replace(EMBEDDING_PATH)
    print(f"Saved {len(encoded)} embeddings to {EMBEDDING_PATH}")


if __name__ == "__main__":
    main()

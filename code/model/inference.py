import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from esm2_encoder import DEFAULT_ESM_MODEL, encode_sequences
from train import CHECKPOINT_PATH, CLASS_IDS, CLASS_NAMES, combine_features, load_checkpoint


def load_sequences(file_path):
    data = pd.read_excel(file_path)
    column = "seq" if "seq" in data.columns else data.columns[0]
    records = [
        (index + 1, sequence.strip().upper())
        for index, sequence in enumerate(data[column])
        if isinstance(sequence, str) and sequence.strip()
    ]
    if not records:
        raise ValueError("The input file does not contain peptide sequences.")
    return records


def predict_peptides(model, records, embeddings):
    sequence_ids, sequences = zip(*records)
    features = combine_features(sequences, embeddings)
    if list(model.classes_) != CLASS_IDS or model.n_features_in_ != features.shape[1]:
        raise ValueError("The checkpoint does not match the four-class FuncTriPep feature layout.")

    probabilities = model.predict_proba(features)
    predicted = model.predict(features)
    results = pd.DataFrame({
        "Sequence ID": sequence_ids,
        "Sequence": sequences,
        "Predicted class": [CLASS_NAMES[class_id] for class_id in predicted],
        "Predicted probability": probabilities[np.arange(len(predicted)), predicted],
        **{f"{name} probability": probabilities[:, index] for index, name in enumerate(CLASS_NAMES)},
    })
    # The binary decision is derived from the four-class prediction, as in the OvR evaluation.
    results["ACEIP vs. rest"] = np.where(predicted == CLASS_IDS[0], "ACEIP", "Non-ACEIP")
    results["Non-ACEIP probability"] = probabilities[:, 1:].sum(axis=1)
    results = results.sort_values("ACEIP probability", ascending=False, kind="stable").reset_index(drop=True)
    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    return results


def main():
    parser = argparse.ArgumentParser(description="Predict and rank peptide functions with FuncTriPep.")
    parser.add_argument("input", nargs="?", type=Path, default=Path("original_data.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("peptide_ace_binary_predictions.xlsx"))
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--esm-model", default=DEFAULT_ESM_MODEL, help="Hugging Face model ID or local directory.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    args = parser.parse_args()

    records = load_sequences(args.input)
    print(f"Loaded {len(records)} peptide records.")
    model = load_checkpoint(args.checkpoint)
    embeddings = encode_sequences([sequence for _, sequence in records], args.esm_model, args.device)
    results = predict_peptides(model, records, embeddings)

    # Preserve an overall ranking and separate worksheets for the four predicted classes.
    with pd.ExcelWriter(args.output) as writer:
        results.to_excel(writer, sheet_name="Predictions", index=False)
        for name in CLASS_NAMES:
            selected = results[results["Predicted class"] == name].sort_values(
                f"{name} probability", ascending=False, kind="stable"
            )
            selected.to_excel(writer, sheet_name=name, index=False)

    print(results["Predicted class"].value_counts().reindex(CLASS_NAMES, fill_value=0).to_string())
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path

from train import (
    CHECKPOINT_PATH,
    CLASS_IDS,
    CLASS_NAMES,
    EMBEDDING_COLUMNS,
    HANDCRAFTED_COLUMNS,
    StudyCheckpoint,
    load_checkpoint,
    load_training_data,
    print_evaluation,
    split_data,
)


def plot_shap(model, features, class_name, output_path):
    import matplotlib.pyplot as plt
    import shap

    plt.switch_backend("Agg")
    class_id = CLASS_NAMES.index(class_name)
    if isinstance(model, StudyCheckpoint):
        transformed = model.transform(features)
        classifier = model.classifier
        class_id = model.output_indices[class_id]
    else:
        transformed = model.named_steps["features"].transform(features)
        classifier = model.named_steps["classifier"]
    contributions = classifier.booster_.predict(transformed, pred_contrib=True)
    # LightGBM returns a block of feature contributions and a base value for each class.
    contributions = contributions.reshape(
        len(features), classifier.booster_.num_model_per_iteration(), transformed.shape[1] + 1
    )
    feature_names = [f"ESM2_{name}" for name in EMBEDDING_COLUMNS] + HANDCRAFTED_COLUMNS
    shap.summary_plot(
        contributions[:, class_id, :-1],
        transformed,
        feature_names=feature_names,
        max_display=15,
        show=False,
    )
    plt.title(f"{class_name} SHAP feature contributions")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate FuncTriPep on its held-out test partition.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--shap-output", type=Path, help="Save a SHAP summary plot for the selected class.")
    parser.add_argument("--shap-class", choices=CLASS_NAMES, default="ACEIP")
    args = parser.parse_args()

    features, labels = load_training_data()
    _, X_test, _, y_test = split_data(features, labels)
    model = load_checkpoint(args.checkpoint)
    if list(model.classes_) != CLASS_IDS or model.n_features_in_ != features.shape[1]:
        raise ValueError("The checkpoint does not match the four-class FuncTriPep feature layout.")
    print(f"Test records: {len(y_test)}")
    print_evaluation(model, X_test, y_test)
    if args.shap_output:
        plot_shap(model, X_test, args.shap_class, args.shap_output)


if __name__ == "__main__":
    main()

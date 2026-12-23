import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).resolve().parent
DATA_PATH = MODEL_DIR.parents[1] / "data" / "merged_data_updated1.xlsx"
EMBEDDING_PATH = MODEL_DIR / "esm2_encoded_data.csv"
CHECKPOINT_PATH = MODEL_DIR.parent / "checkpoints" / "best_final_classifier_model2.pkl"
CLASS_NAMES = ("ACEIP", "ABP", "ACP", "Negative")
CLASS_IDS = list(range(len(CLASS_NAMES)))
EMBEDDING_COLUMNS = [str(i) for i in range(1280)]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def extract_sequence_features(sequence):
    features = {"length": len(sequence)}
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        features[f"freq_{aa}"] = sequence.count(aa) / len(sequence)
    residue_groups = {
        "hydrophobic_freq": "AILFMWV",
        "polar_freq": "NQSTY",
        "charged_freq": "DEKRH",
        "acidic_freq": "DE",
        "basic_freq": "KRH",
    }
    for name, residues in residue_groups.items():
        features[name] = sum(aa in residues for aa in sequence) / len(sequence)
    features["has_proline"] = int("P" in sequence)
    features["has_cysteine"] = int("C" in sequence)
    features["has_tryptophan"] = int("W" in sequence)
    features["aromatic_freq"] = sum(aa in "FWYH" for aa in sequence) / len(sequence)
    return features


HANDCRAFTED_COLUMNS = list(extract_sequence_features("A"))

# Output IDs and normalization statistics used by the supplied study checkpoint.
# The public class IDs always follow CLASS_NAMES.
STUDY_OUTPUT_IDS = (0, 2, 4, 5)
STUDY_SCALING = {
    "length": (13.626648824316574, 13.823669335758686),
    "freq_A": (0.06840241945722035, 0.10535981387746156),
    "freq_C": (0.02570775989395813, 0.06818072349311279),
    "freq_D": (0.03439556006868842, 0.07702736165211621),
    "freq_E": (0.04207899881544811, 0.08923887144875956),
    "freq_F": (0.04886635688631832, 0.09077330329749482),
    "freq_G": (0.07212983512691341, 0.10605261078808008),
    "freq_H": (0.03212306044658859, 0.09478220553837431),
    "freq_I": (0.05044572896705927, 0.08973641487382295),
    "freq_K": (0.07330530402403901, 0.11481798630717073),
    "freq_L": (0.09794859173767197, 0.12640198212735945),
    "freq_M": (0.02075952120193636, 0.06519236644482181),
    "freq_N": (0.03076072768981969, 0.07056350413464806),
    "freq_P": (0.08112147132042315, 0.12479871592086529),
    "freq_Q": (0.03409600187331791, 0.07913023541232182),
    "freq_R": (0.05458128638665672, 0.10234333500655772),
    "freq_S": (0.04742385290249501, 0.08481238174735541),
    "freq_T": (0.03967637092289181, 0.08152030914187292),
    "freq_V": (0.06340569490975802, 0.1020907618608555),
    "freq_W": (0.03165217060029603, 0.08516229535713743),
    "freq_Y": (0.04732807969503070, 0.1102662501943788),
    "hydrophobic_freq": (0.3814804837602603, 0.2081056900177419),
    "polar_freq": (0.19928503308355514, 0.18314024626665035),
    "charged_freq": (0.2364842097414209, 0.18934409679917971),
    "acidic_freq": (0.07647455888413653, 0.12032925280971124),
    "basic_freq": (0.16000965085728433, 0.1671280169164541),
    "has_proline": (0.46874402599885301, 0.49902210781611633),
    "has_cysteine": (0.19346205314471421, 0.39501200885257393),
    "has_tryptophan": (0.2368571974765819, 0.42515393151201297),
    "aromatic_freq": (0.15996966762823367, 0.17634445830379364),
}


class StudyCheckpoint:
    """Expose the four target probabilities of the supplied study classifier."""

    classes_ = np.array(CLASS_IDS)

    def __init__(self, classifier):
        self.classifier = classifier
        self.n_features_in_ = classifier.n_features_in_
        self.output_indices = [list(classifier.classes_).index(label) for label in STUDY_OUTPUT_IDS]

    def transform(self, features):
        scaled = features[HANDCRAFTED_COLUMNS].astype(float).copy()
        for name, (mean, scale) in STUDY_SCALING.items():
            scaled[name] = (scaled[name] - mean) / scale
        return pd.concat([features[EMBEDDING_COLUMNS], scaled], axis=1)

    def predict_proba(self, features):
        probabilities = self.classifier.predict_proba(self.transform(features))[:, self.output_indices]
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def predict(self, features):
        return self.classes_[np.argmax(self.predict_proba(features), axis=1)]


def load_checkpoint(path=CHECKPOINT_PATH):
    model = joblib.load(path)
    if model.n_features_in_ != len(EMBEDDING_COLUMNS) + len(HANDCRAFTED_COLUMNS):
        raise ValueError("The checkpoint must accept the 1,310-dimensional feature vector.")
    if isinstance(model, Pipeline) and list(model.classes_) == CLASS_IDS:
        return model
    if isinstance(model, LGBMClassifier) and set(STUDY_OUTPUT_IDS).issubset(model.classes_):
        return StudyCheckpoint(model)
    raise ValueError("The checkpoint does not contain the four target outputs.")


def read_dataset():
    data = pd.read_excel(DATA_PATH)
    if not data["seq"].map(lambda seq: isinstance(seq, str) and bool(seq.strip())).all():
        raise ValueError("Every dataset record must contain a peptide sequence.")
    if set(data["label"]) != set(CLASS_IDS):
        raise ValueError("Dataset labels must contain exactly the four class IDs 0, 1, 2, and 3.")
    return data


def combine_features(sequences, embeddings):
    """Construct the joint representation in the same order for training and prediction."""
    embeddings = pd.DataFrame(embeddings, columns=EMBEDDING_COLUMNS)
    handcrafted = pd.DataFrame(
        [extract_sequence_features(seq) for seq in sequences],
        columns=HANDCRAFTED_COLUMNS,
    )
    if len(embeddings) != len(handcrafted):
        raise ValueError("Sequence and embedding counts differ.")
    features = pd.concat([embeddings.reset_index(drop=True), handcrafted], axis=1)
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("The joint feature matrix contains missing or non-finite values.")
    return features


def load_training_data():
    data = read_dataset()
    encoded = pd.read_csv(EMBEDDING_PATH)
    if list(encoded.columns) != EMBEDDING_COLUMNS + ["label"]:
        raise ValueError("The embedding cache must contain 1,280 dimensions and a label column.")
    if len(data) != len(encoded) or not np.array_equal(data["label"], encoded["label"]):
        raise ValueError("Dataset and embedding cache must have matching record order and labels.")
    features = combine_features(data["seq"], encoded[EMBEDDING_COLUMNS])
    return features, data["label"].astype(int)


def split_data(features, labels):
    return train_test_split(
        features, labels, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels
    )


def lightgbm_classifier():
    return LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASS_NAMES),
        n_estimators=100,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        n_jobs=8,
        verbosity=-1,
    )


def build_model(classifier, feature_set="combined"):
    # Fit scaling parameters on the training partition and store them in the checkpoint.
    transformers = []
    if feature_set in ("combined", "embedding"):
        transformers.append(("embedding", "passthrough", EMBEDDING_COLUMNS))
    if feature_set in ("combined", "handcrafted"):
        transformers.append(("handcrafted", StandardScaler(), HANDCRAFTED_COLUMNS))
    preprocessing = ColumnTransformer(transformers)
    return Pipeline([("features", preprocessing), ("classifier", classifier)])


def evaluate_model(model, features, labels):
    predicted = model.predict(features)
    probabilities = model.predict_proba(features)
    matrix = confusion_matrix(labels, predicted, labels=CLASS_IDS)
    rows = []
    for class_id, name in enumerate(CLASS_NAMES):
        true_binary = (np.asarray(labels) == class_id).astype(int)
        predicted_binary = (predicted == class_id).astype(int)
        tn, fp, fn, tp = confusion_matrix(
            true_binary, predicted_binary, labels=[0, 1]
        ).ravel()
        rows.append({
            "Function": name,
            "N": int(tp + fn),
            "ACC": accuracy_score(true_binary, predicted_binary),
            "BACC": balanced_accuracy_score(true_binary, predicted_binary),
            "Precision": precision_score(true_binary, predicted_binary, zero_division=0),
            "Recall": recall_score(true_binary, predicted_binary, zero_division=0),
            "SP": tn / (tn + fp),
            "F1": f1_score(true_binary, predicted_binary, zero_division=0),
            "MCC": matthews_corrcoef(true_binary, predicted_binary),
            "ROC-AUC": roc_auc_score(true_binary, probabilities[:, class_id]),
        })

    per_class = pd.DataFrame(rows).set_index("Function")
    overall = {
        "ACC": accuracy_score(labels, predicted),
        "BACC": balanced_accuracy_score(labels, predicted),
        "Precision": precision_score(labels, predicted, average="macro", zero_division=0),
        "Recall": recall_score(labels, predicted, average="macro", zero_division=0),
        "SP": per_class["SP"].mean(),
        "F1": f1_score(labels, predicted, average="macro", zero_division=0),
        "MCC": matthews_corrcoef(labels, predicted),
        "ROC-AUC": per_class["ROC-AUC"].mean(),
    }
    return overall, per_class, matrix


def print_evaluation(model, features, labels):
    overall, per_class, matrix = evaluate_model(model, features, labels)
    print("\nFour-class confusion matrix (rows: true, columns: predicted)")
    print(pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
    print("\nFour-class metrics (macro-averaged where applicable)")
    print(pd.Series(overall).to_string(float_format=lambda value: f"{value:.4f}"))
    print("\nOne-vs-rest metrics")
    print(per_class.to_string(float_format=lambda value: f"{value:.4f}"))
    return overall


def compare_algorithms(X_train, X_test, y_train, y_test, full_metrics):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    classifiers = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=8),
        "SVM": SVC(kernel="rbf", random_state=RANDOM_STATE, probability=True),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=8),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE),
    }
    results = {"LightGBM": full_metrics}
    for name, classifier in classifiers.items():
        print(f"Training {name}...", flush=True)
        model = build_model(classifier)
        model.fit(X_train, y_train)
        results[name] = evaluate_model(model, X_test, y_test)[0]
    print("\nEight-algorithm comparison")
    print(pd.DataFrame.from_dict(results, orient="index").to_string(
        float_format=lambda value: f"{value:.4f}"
    ))


def compare_feature_sets(X_train, X_test, y_train, y_test, full_metrics):
    results = {"FuncTriPep": full_metrics}
    for name, feature_set in (("Only ESM-2", "embedding"), ("Only handcrafted", "handcrafted")):
        print(f"Training {name}...", flush=True)
        model = build_model(lightgbm_classifier(), feature_set)
        model.fit(X_train, y_train)
        results[name] = evaluate_model(model, X_test, y_test)[0]
    print("\nFeature ablation comparison")
    print(pd.DataFrame.from_dict(results, orient="index").to_string(
        float_format=lambda value: f"{value:.4f}"
    ))


def main():
    parser = argparse.ArgumentParser(description="Train the four-class FuncTriPep classifier.")
    parser.add_argument("--output", type=Path, default=CHECKPOINT_PATH, help="Path for the trained checkpoint.")
    parser.add_argument("--compare", action="store_true", help="Also compare all eight classifiers.")
    parser.add_argument("--ablation", action="store_true", help="Also train single-feature models.")
    args = parser.parse_args()

    features, labels = load_training_data()
    X_train, X_test, y_train, y_test = split_data(features, labels)
    print(f"Dataset: {len(labels)} records, {features.shape[1]} features")
    print(f"Training: {len(y_train)} records, test: {len(y_test)} records")
    print("Training LightGBM...", flush=True)
    model = build_model(lightgbm_classifier())
    model.fit(X_train, y_train)
    full_metrics = print_evaluation(model, X_test, y_test)

    with TemporaryDirectory(dir=args.output.parent) as temp:
        checkpoint = Path(temp) / args.output.name
        joblib.dump(model, checkpoint)
        checkpoint.replace(args.output)
    print(f"Saved model: {args.output}", flush=True)

    if args.compare:
        compare_algorithms(X_train, X_test, y_train, y_test, full_metrics)
    if args.ablation:
        compare_feature_sets(X_train, X_test, y_train, y_test, full_metrics)


if __name__ == "__main__":
    main()

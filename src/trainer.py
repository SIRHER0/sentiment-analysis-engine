"""
Model Training Engine
---------------------

Trains and evaluates three sentiment classification models:

1. Logistic Regression
2. Multinomial Naive Bayes
3. Linear SVM with probability calibration

The training process uses:
- Stratified train/test split.
- TF-IDF feature extraction.
- Pipeline-based cross-validation to prevent data leakage.
- GridSearchCV for hyperparameter tuning.
- Independent final evaluation on the test set.
"""

import json
from src.utils import setup_logger

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


from src.config import (
    DATASET_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)

from src.data_loader import load_dataset


logger = setup_logger(__name__)


# --------------------------------------------------
# Training Configuration
# --------------------------------------------------

CV_FOLDS = 3

SCORING_METRIC = "f1_macro"

N_JOBS = 1

CLASS_LABELS = ["negative", "positive"]

MODEL_CONFIGURATIONS = {
    "logistic_regression": {
        "model": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "parameters": {
            "model__C": [0.1, 1.0, 10.0],
        },
    },

    "naive_bayes": {
        "model": MultinomialNB(),
        "parameters": {
            "model__alpha": [0.1, 0.5, 1.0],
        },
    },

    "linear_svm": {
        "model": CalibratedClassifierCV(
            estimator=LinearSVC(
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            cv=3,
        ),
        "parameters": {
            "model__estimator__C": [0.1, 1.0, 10.0],
        },
    },
}


# --------------------------------------------------
# Pipeline Creation
# --------------------------------------------------

def create_pipeline(classifier):
    """
    Create a complete text classification pipeline.

    TF-IDF is fitted independently inside each
    cross-validation training fold.
    """

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=50000,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("model", classifier),
        ]
    )


# --------------------------------------------------
# Model Evaluation
# --------------------------------------------------

def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate a trained model on the independent test set.
    """

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label="positive",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label="positive",
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label="positive",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_LABELS,
        target_names=CLASS_LABELS,
        zero_division=0,
    )

    # Save classification report.
    report_path = (
        OUTPUTS_DIR / f"{model_name}_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(f"Model: {model_name}\n\n")
        file.write(report)

    # Generate confusion matrix.
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_LABELS,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_LABELS,
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
    )

    ax.set_title(f"{model_name.replace('_', ' ').title()}")

    plt.tight_layout()

    matrix_path = (
        OUTPUTS_DIR / f"{model_name}_confusion_matrix.png"
    )

    fig.savefig(
        matrix_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    logger.info(
        "%s | Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
        model_name,
        accuracy,
        precision,
        recall,
        f1,
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Macro F1": macro_f1,
    }


# --------------------------------------------------
# Training Process
# --------------------------------------------------

def train_all_models():
    """
    Train, tune, evaluate, and save all configured models.
    """

    logger.info("=" * 55)
    logger.info("STARTING SENTIMENT ANALYSIS MODEL TRAINING")
    logger.info("=" * 55)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned dataset.
    df = load_dataset(DATASET_PATH)

    X = df["review"]
    y = df["sentiment"]

    logger.info("Dataset size: %d", len(df))

    # 2. Split the dataset.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info("Training samples: %d", len(X_train))
    logger.info("Testing samples: %d", len(X_test))

    results = []

    # 3. Train each model.
    for model_name, configuration in MODEL_CONFIGURATIONS.items():

        logger.info("-" * 55)
        logger.info("Training model: %s", model_name)
        logger.info("-" * 55)

        pipeline = create_pipeline(
            configuration["model"]
        )

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=configuration["parameters"],
            scoring=SCORING_METRIC,
            cv=CV_FOLDS,
            n_jobs=N_JOBS,
            pre_dispatch=1,
            refit=True,
            verbose=1,
            return_train_score=False,
        )

        # Fit only on the training set.
        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        logger.info(
            "Best parameters for %s: %s",
            model_name,
            search.best_params_,
        )

        logger.info(
            "Best cross-validation F1 Macro: %.4f",
            search.best_score_,
        )

        # 4. Save the complete fitted pipeline.
        model_path = MODELS_DIR / f"{model_name}.pkl"

        joblib.dump(
            best_model,
            model_path,
        )

        logger.info("Saved model to: %s", model_path)

        # 5. Evaluate on the independent test set.
        model_results = evaluate_model(
            model=best_model,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
        )

        model_results["CV Macro F1"] = search.best_score_

        results.append(model_results)

    # 6. Save model comparison.
    comparison_df = pd.DataFrame(results)

    comparison_path = OUTPUTS_DIR / "model_comparison.csv"

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    # 7. Save training metadata.
    metadata = {
        "dataset": str(DATASET_PATH),
        "total_samples": len(df),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cross_validation_folds": CV_FOLDS,
        "scoring_metric": SCORING_METRIC,
        "models": {
            row["Model"]: {
                "accuracy": float(row["Accuracy"]),
                "precision": float(row["Precision"]),
                "recall": float(row["Recall"]),
                "f1": float(row["F1"]),
                "macro_f1": float(row["Macro F1"]),
                "cv_macro_f1": float(row["CV Macro F1"]),
            }
            for row in results
        },
    }

    metadata_path = OUTPUTS_DIR / "training_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("=" * 55)
    logger.info("ALL MODELS TRAINED SUCCESSFULLY")
    logger.info("=" * 55)

    logger.info("\n%s", comparison_df.to_string(index=False))

    logger.info("Comparison saved to: %s", comparison_path)
    logger.info("Metadata saved to: %s", metadata_path)

    return comparison_df


if __name__ == "__main__":
    train_all_models()
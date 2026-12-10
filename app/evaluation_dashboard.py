import math

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import OUTPUTS_DIR


MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "linear_svm": "Linear SVM",
}

METRIC_COLUMNS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "Macro F1",
    "CV Macro F1",
]

REQUIRED_COLUMNS = ["Model", *METRIC_COLUMNS]


def load_model_comparison():
    """
    Load and validate model comparison results.
    """

    csv_file = OUTPUTS_DIR / "model_comparison.csv"

    if not csv_file.exists():
        raise FileNotFoundError(
            f"Model comparison file not found: {csv_file}"
        )

    try:
        df = pd.read_csv(csv_file)

    except (
        pd.errors.ParserError,
        UnicodeDecodeError,
        OSError,
        ValueError,
    ) as error:
        raise ValueError(
            f"Could not read model comparison file: {error}"
        ) from error

    if df.empty:
        raise ValueError(
            "Model comparison file is empty."
        )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    if df.isnull().any().any():
        raise ValueError(
            "Model comparison file contains missing values."
        )

    df["Model"] = df["Model"].astype(str).str.strip()

    if df["Model"].duplicated().any():
        raise ValueError(
            "Model comparison file contains duplicate models."
        )

    expected_models = set(MODEL_NAMES.keys())
    actual_models = set(df["Model"])

    missing_models = expected_models - actual_models
    unexpected_models = actual_models - expected_models

    if missing_models or unexpected_models:
        raise ValueError(
            "Unexpected model configuration. "
            f"Missing models: {sorted(missing_models)}. "
            f"Unexpected models: {sorted(unexpected_models)}."
        )

    for column in METRIC_COLUMNS:

        try:
            df[column] = pd.to_numeric(
                df[column],
                errors="raise",
            )

        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Non-numeric values found in column: {column}"
            ) from error

        if not df[column].map(math.isfinite).all():
            raise ValueError(
                f"Non-finite metric values found in column: {column}"
            )

        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Metric values must be between 0 and 1: {column}"
            )

    df["Model"] = df["Model"].map(MODEL_NAMES)

    return df.reset_index(drop=True)


def get_best_model(df, metric):
    """
    Return the model with the highest value for a metric.
    """

    best_index = df[metric].idxmax()

    return df.loc[best_index]


def show_metric_comparison(df, metric):
    """
    Display a bar chart comparing models for one metric.
    """

    fig, ax = plt.subplots(figsize=(9, 4))

    try:
        bars = ax.bar(
            df["Model"],
            df[metric],
        )

        ax.set_title(f"{metric} Comparison")
        ax.set_ylabel(metric)
        ax.set_ylim(0, 1.08)

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        ax.tick_params(
            axis="x",
            rotation=15,
        )

        plt.setp(
            ax.get_xticklabels(),
            ha="right",
        )

        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

    finally:
        plt.close(fig)


def show_confusion_matrices():
    """
    Display confusion matrices for all trained models.
    """

    st.subheader("Confusion Matrices")

    for model_key, model_name in MODEL_NAMES.items():

        image_path = (
            OUTPUTS_DIR
            / f"{model_key}_confusion_matrix.png"
        )

        with st.expander(
            f"📊 {model_name}",
            expanded=False,
        ):

            if not image_path.exists():
                st.warning(
                    f"Confusion matrix not found: {image_path.name}"
                )
                continue

            try:
                image = plt.imread(image_path)

                st.image(
                    image,
                    caption=f"{model_name} Confusion Matrix",
                    use_container_width=True,
                )

            except (OSError, ValueError) as error:
                st.error(
                    f"Could not load {image_path.name}: {error}"
                )


def show_performance_overview(df):
    """
    Display the best model for each evaluation metric.
    """

    st.subheader("Performance Overview")

    metrics = [
        ("Accuracy", "Best Accuracy"),
        ("Precision", "Best Precision"),
        ("Recall", "Best Recall"),
        ("Macro F1", "Best Macro F1"),
        ("CV Macro F1", "Best CV Macro F1"),
    ]

    columns = st.columns(len(metrics))

    for column, (metric, title) in zip(columns, metrics):

        best_model = get_best_model(df, metric)

        with column:
            st.metric(
                label=title,
                value=f"{best_model[metric] * 100:.2f}%",
                delta=best_model["Model"],
            )


def show_complete_comparison(df):
    """
    Display all evaluation metrics in a table.
    """

    st.subheader("Complete Model Comparison")

    display_df = df.copy()

    for column in METRIC_COLUMNS:
        display_df[column] = (
            display_df[column] * 100
        ).round(2)

    display_df = display_df.rename(
        columns={
            "Model": "Model",
            "Accuracy": "Accuracy (%)",
            "Precision": "Precision (%)",
            "Recall": "Recall (%)",
            "F1": "F1 Score (%)",
            "Macro F1": "Macro F1 (%)",
            "CV Macro F1": "CV Macro F1 (%)",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )


def show_performance_charts(df):
    """
    Display charts for all evaluation metrics.
    """

    st.subheader("Performance Charts")

    chart_columns = st.columns(2)

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "Macro F1",
        "CV Macro F1",
    ]

    for index, metric in enumerate(metrics):

        with chart_columns[index % 2]:
            show_metric_comparison(df, metric)


def show_performance_interpretation(df):
    """
    Generate a dynamic interpretation of model performance.
    """

    st.subheader("Model Performance Interpretation")

    accuracy_winner = get_best_model(df, "Accuracy")
    precision_winner = get_best_model(df, "Precision")
    recall_winner = get_best_model(df, "Recall")
    f1_winner = get_best_model(df, "F1")
    macro_f1_winner = get_best_model(df, "Macro F1")
    cv_winner = get_best_model(df, "CV Macro F1")

    baseline = df.loc[
        df["Model"] == MODEL_NAMES["naive_bayes"]
    ].iloc[0]

    st.markdown(
        f"""
        - **Best Accuracy:** {accuracy_winner['Model']} achieved
          {accuracy_winner['Accuracy'] * 100:.2f}% accuracy.

        - **Best Precision:** {precision_winner['Model']} achieved
          {precision_winner['Precision'] * 100:.2f}% precision.

        - **Best Recall:** {recall_winner['Model']} achieved
          {recall_winner['Recall'] * 100:.2f}% recall.

        - **Best F1 Score:** {f1_winner['Model']} achieved
          {f1_winner['F1'] * 100:.2f}% F1 score.

        - **Best Macro F1:** {macro_f1_winner['Model']} achieved
          {macro_f1_winner['Macro F1'] * 100:.2f}% Macro F1.

        - **Best Cross-Validation Score:** {cv_winner['Model']}
          achieved {cv_winner['CV Macro F1'] * 100:.2f}% CV Macro F1.

        - **Baseline Model:** Naive Bayes achieved
          {baseline['Accuracy'] * 100:.2f}% accuracy and
          {baseline['Macro F1'] * 100:.2f}% Macro F1.
        """
    )

    st.info(
        """
        **Evaluation Notes**

        - Accuracy, Precision, Recall, F1, and Macro F1
          are calculated using the independent held-out test set.

        - CV Macro F1 represents the average cross-validation
          performance during model selection on the training data.

        - A higher score indicates better performance for
          the corresponding metric.

        - Small differences between models should be interpreted
          carefully and do not necessarily indicate a meaningful
          practical improvement.
        """
    )


def show_model_comparison():
    """
    Main entry point for the model evaluation dashboard.
    """

    st.divider()

    st.header("📊 Model Evaluation Dashboard")

    try:
        df = load_model_comparison()

    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    show_performance_overview(df)

    st.divider()

    show_complete_comparison(df)

    st.divider()

    show_performance_charts(df)

    st.divider()

    show_confusion_matrices()

    st.divider()

    show_performance_interpretation(df)
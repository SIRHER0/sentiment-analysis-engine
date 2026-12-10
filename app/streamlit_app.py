import hashlib
import io
import math
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Add project root to Python import path.
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evaluation_dashboard import show_model_comparison
from src.predictor import SentimentPredictor
from src.preprocessing import preprocess_text


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Sentiment Analysis Engine",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# APPLICATION LIMITS
# =========================================================

MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024

MAX_BATCH_ROWS = 5000

SUPPORTED_ENCODINGS = [
    "utf-8-sig",
    "utf-8",
    "utf-16",
]

SUPPORTED_SEPARATORS = {
    "Comma (,)": ",",
    "Semicolon (;)": ";",
    "Tab": "\t",
}


# =========================================================
# MODEL CONFIGURATION
# =========================================================

MODEL_OPTIONS = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
    "linear_svm": "Linear SVM",
}


MODEL_INFO = {
    "logistic_regression": {
        "name": "Logistic Regression",
        "description": (
            "A linear classification algorithm that estimates "
            "the probability of positive and negative sentiment."
        ),
        "strengths": (
            "Strong performance, efficient training, "
            "and interpretable classification behavior."
        ),
        "algorithm": "Linear Probabilistic Classifier",
    },
    "naive_bayes": {
        "name": "Multinomial Naive Bayes",
        "description": (
            "A probabilistic classifier based on Bayes' theorem. "
            "It estimates sentiment using word-related features."
        ),
        "strengths": (
            "Fast training, low computational cost, "
            "and a useful baseline for text classification."
        ),
        "algorithm": "Probabilistic Classifier",
    },
    "linear_svm": {
        "name": "Linear Support Vector Machine",
        "description": (
            "A linear classification algorithm that finds "
            "a decision boundary separating sentiment classes."
        ),
        "strengths": (
            "Effective with high-dimensional sparse text features "
            "and strong classification performance."
        ),
        "algorithm": "Maximum-Margin Classifier",
    },
}


# =========================================================
# THEME
# =========================================================

PRIMARY = "#4F46E5"
SECONDARY = "#06B6D4"


# =========================================================
# SESSION STATE
# =========================================================

SESSION_DEFAULTS = {
    "review_text": "",
    "single_results": None,
    "batch_results": None,
    "batch_signature": None,
}

for key, default_value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_value


# =========================================================
# CACHED MODEL LOADING
# =========================================================

@st.cache_resource
def load_predictor(model_name):
    """
    Load each trained model once and reuse it across reruns.
    """
    return SentimentPredictor(model_name)


# =========================================================
# GENERAL HELPERS
# =========================================================

def calculate_file_signature(file_bytes, encoding, separator):
    """
    Generate a SHA-256 signature using file content and
    CSV parsing settings.

    Changing the file, encoding, or separator invalidates
    previously stored batch predictions.
    """
    signature = hashlib.sha256()

    signature.update(file_bytes)
    signature.update(b"\0")
    signature.update(encoding.encode("utf-8"))
    signature.update(b"\0")
    signature.update(separator.encode("utf-8"))

    return signature.hexdigest()


def validate_probability(value):
    """
    Validate a probability percentage before displaying it.
    """
    try:
        value = float(value)

    except (TypeError, ValueError):
        raise ValueError("Probability must be numeric.")

    if not math.isfinite(value):
        raise ValueError("Probability must be finite.")

    if not 0 <= value <= 100:
        raise ValueError(
            "Probability must be between 0 and 100."
        )

    return value


def validate_prediction_result(result):
    """
    Validate the structure and values returned by a predictor.
    """
    if not isinstance(result, dict):
        raise ValueError("Invalid prediction result.")

    prediction = result.get("prediction")

    if prediction not in {"Positive", "Negative"}:
        raise ValueError("Unexpected prediction label.")

    confidence = validate_probability(
        result.get("confidence")
    )

    probabilities = result.get("probabilities")

    if not isinstance(probabilities, dict):
        raise ValueError("Invalid probability dictionary.")

    positive = validate_probability(
        probabilities.get("Positive")
    )

    negative = validate_probability(
        probabilities.get("Negative")
    )

    if not math.isclose(
        positive + negative,
        100.0,
        abs_tol=0.1,
    ):
        raise ValueError(
            "Class probabilities do not sum to approximately 100%."
        )

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            "Positive": positive,
            "Negative": negative,
        },
    }


def clear_batch_results():
    """
    Remove stored batch results and their associated signature.
    """
    st.session_state.batch_results = None
    st.session_state.batch_signature = None


def get_batch_output_columns():
    """
    Return all column names generated by batch prediction.
    """
    output_columns = []

    for model_name in MODEL_OPTIONS.values():

        output_columns.extend([
            f"{model_name} Prediction",
            f"{model_name} Confidence (%)",
        ])

    output_columns.extend([
        "Processing Status",
        "Processing Error",
    ])

    return output_columns


def sanitize_csv_cell(value):
    """
    Neutralize spreadsheet formula injection in user-controlled
    string values before CSV export.

    The original in-memory DataFrame is not modified.
    """
    if not isinstance(value, str):
        return value

    stripped_value = value.lstrip(" \t\r\n")

    starts_with_formula = (
        stripped_value.startswith(("=", "+", "-", "@"))
    )

    starts_with_control_character = (
        value.startswith(("\t", "\r", "\n"))
    )

    if starts_with_formula or starts_with_control_character:
        return "'" + value

    return value


# =========================================================
# CALLBACKS
# =========================================================

def clear_review():
    st.session_state.review_text = ""
    st.session_state.single_results = None


def load_example(review):
    st.session_state.review_text = review
    st.session_state.single_results = None


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    f"""
    <style>

    .main {{
        background-color: #0E1117;
    }}

    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }}

    /* Metric Cards */
    div[data-testid="stMetric"] {{
        background: #1E293B;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 18px;
        text-align: center;
        color: #F8FAFC !important;
    }}

    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricDelta"],
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] p,
    div[data-testid="stMetric"] span {{
        color: #F8FAFC !important;
    }}

    .stButton > button {{
        width: 100%;
        min-height: 48px;
        border-radius: 12px;
        border: none;
        background: linear-gradient(
            90deg,
            {PRIMARY},
            {SECONDARY}
        );
        color: white;
        font-size: 15px;
        font-weight: 600;
    }}

    .stButton > button:hover {{
        opacity: 0.9;
        transition: 0.2s;
    }}

    textarea {{
        border-radius: 12px !important;
    }}

    .hero {{
        background: linear-gradient(
            135deg,
            {PRIMARY},
            {SECONDARY}
        );
        border-radius: 22px;
        padding: 45px 25px;
        color: white;
        text-align: center;
        margin-bottom: 25px;
    }}

    .hero h1 {{
        font-size: 42px;
        margin-bottom: 10px;
    }}

    .hero p {{
        font-size: 17px;
        opacity: 0.95;
    }}

    .footer {{
        text-align: center;
        color: gray;
        padding-top: 35px;
    }}

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <h1>🎬 Sentiment Analysis Engine</h1>
        <p>An End-to-End NLP Movie Review Classification System</p>
        <p>TF-IDF Feature Extraction | Machine Learning | Model Evaluation</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# TECHNOLOGY BADGES
# =========================================================

badge1, badge2, badge3, badge4, badge5 = st.columns(5)

with badge1:
    st.info("🐍 Python")

with badge2:
    st.info("🧠 Scikit-Learn")

with badge3:
    st.info("📊 Streamlit")

with badge4:
    st.info("📄 TF-IDF")

with badge5:
    st.info("🎥 IMDb Dataset")


# =========================================================
# PROJECT OVERVIEW
# =========================================================

st.header("📊 Project Overview")

overview1, overview2, overview3, overview4 = st.columns(4)

with overview1:
    st.metric(
        "📄 Dataset",
        "50,000",
        "IMDb Reviews",
    )

with overview2:
    st.metric(
        "🤖 Models",
        "3",
        "ML Classifiers",
    )

with overview3:
    st.metric(
        "🧠 Features",
        "TF-IDF",
        "Text Vectorization",
    )

with overview4:
    st.metric(
        "🎯 Classes",
        "2",
        "Positive / Negative",
    )


st.write("")

info_col1, info_col2 = st.columns([2, 1])

with info_col1:
    st.success(
        """
        ### 🚀 System Features

        - End-to-End NLP Pipeline
        - Text Preprocessing
        - TF-IDF Feature Extraction
        - Logistic Regression
        - Multinomial Naive Bayes
        - Linear Support Vector Machine
        - Prediction Confidence
        - Model Evaluation Dashboard
        - Batch CSV Prediction
        """
    )

with info_col2:
    st.info(
        """
        ### 📚 Project Details

        **Task:** Movie Review Sentiment Analysis

        **Dataset:** IMDb Movie Reviews

        **Classes:** Positive / Negative

        **Models:** Three Machine Learning Classifiers

        **Interface:** Streamlit
        """
    )


st.divider()


# =========================================================
# MAIN NAVIGATION
# =========================================================

tab_single, tab_evaluation, tab_batch, tab_information = st.tabs(
    [
        "🔍 Single Review Analysis",
        "📊 Model Evaluation",
        "📂 Batch Prediction",
        "🧠 Model Information",
    ]
)


# =========================================================
# TAB 1: SINGLE REVIEW ANALYSIS
# =========================================================

with tab_single:

    st.header("🔍 Single Review Analysis")

    st.caption(
        "Enter a movie review and compare the predictions "
        "of all three trained machine learning models."
    )

    review = st.text_area(
        "Movie Review",
        key="review_text",
        height=220,
        placeholder="Paste or type a movie review here...",
    )

    button_col1, button_col2 = st.columns(2)

    with button_col1:
        analyze_clicked = st.button(
            "🚀 Analyze Review",
            key="analyze_review",
        )

    with button_col2:
        st.button(
            "🗑 Clear Review",
            key="clear_review",
            on_click=clear_review,
        )

    st.write("")

    # Quick examples.

    st.subheader("🎬 Quick Examples")

    positive_review = (
        "This movie was absolutely fantastic. "
        "The acting was brilliant, the screenplay was engaging, "
        "and every scene kept me interested. Highly recommended!"
    )

    negative_review = (
        "This movie was terrible. Poor acting, "
        "predictable story, and I almost fell asleep. "
        "Definitely not recommended."
    )

    example_col1, example_col2 = st.columns(2)

    with example_col1:
        st.button(
            "😊 Load Positive Review",
            key="positive_example",
            on_click=load_example,
            args=(positive_review,),
        )

    with example_col2:
        st.button(
            "☹️ Load Negative Review",
            key="negative_example",
            on_click=load_example,
            args=(negative_review,),
        )

    # Run predictions.

    if analyze_clicked:

        normalized_review = preprocess_text(review)

        if not normalized_review:
            st.session_state.single_results = None

            st.warning(
                "Please enter a review containing valid text."
            )

        else:

            results = {}
            errors = {}

            progress = st.progress(0)
            status = st.empty()

            for index, (model_key, model_name) in enumerate(
                MODEL_OPTIONS.items()
            ):

                status.write(
                    f"Analyzing with {model_name}..."
                )

                try:
                    predictor = load_predictor(model_key)

                    raw_result = predictor.predict(review)

                    results[model_key] = validate_prediction_result(
                        raw_result
                    )

                except Exception as error:
                    errors[model_key] = str(error)

                progress.progress(
                    (index + 1) / len(MODEL_OPTIONS)
                )

            status.empty()
            progress.empty()

            st.session_state.single_results = {
                "review": review,
                "results": results,
                "errors": errors,
            }

    # Display results.

    saved_results = st.session_state.single_results

    if (
        saved_results is not None
        and saved_results["review"] == review
    ):

        st.divider()

        st.subheader("📊 Model Prediction Comparison")

        results = saved_results["results"]
        errors = saved_results["errors"]

        if errors:

            for model_key, error in errors.items():

                st.error(
                    f"{MODEL_OPTIONS[model_key]}: {error}"
                )

        if results:

            result_columns = st.columns(3)

            for index, (model_key, model_name) in enumerate(
                MODEL_OPTIONS.items()
            ):

                if model_key not in results:
                    continue

                result = results[model_key]

                prediction = result["prediction"]
                confidence = result["confidence"]

                probabilities = result["probabilities"]

                is_positive = prediction == "Positive"

                emoji = "😊" if is_positive else "☹️"

                with result_columns[index]:

                    with st.container(border=True):

                        st.subheader(model_name)

                        st.metric(
                            label="Prediction",
                            value=f"{emoji} {prediction.upper()}",
                        )

                        st.metric(
                            label="Prediction Confidence",
                            value=f"{confidence:.2f}%",
                        )

                        st.divider()

                        st.markdown("**Class Probabilities**")

                        positive_probability = probabilities["Positive"]
                        negative_probability = probabilities["Negative"]

                        st.write(
                            f"😊 Positive: {positive_probability:.2f}%"
                        )

                        st.progress(
                            positive_probability / 100
                        )

                        st.write(
                            f"☹️ Negative: {negative_probability:.2f}%"
                        )

                        st.progress(
                            negative_probability / 100
                        )

            st.caption(
                "Confidence represents the probability estimate "
                "returned by the classifier. It is not a guarantee "
                "that the prediction is correct."
            )

        else:

            st.warning(
                "No model could process this review successfully."
            )

    elif saved_results is None and not analyze_clicked:

        st.info(
            "Enter a movie review, then click Analyze Review "
            "to compare all three models."
        )


# =========================================================
# TAB 2: MODEL EVALUATION
# =========================================================

with tab_evaluation:

    st.header("📊 Model Evaluation Dashboard")

    st.caption(
        "Compare the performance of the three models "
        "using their actual evaluation results."
    )

    show_model_comparison()


# =========================================================
# TAB 3: BATCH PREDICTION
# =========================================================

with tab_batch:

    st.header("📂 Batch Prediction")

    st.caption(
        "Upload a CSV file containing a column named 'review'. "
        "The system will analyze every valid review using all "
        "three trained models."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"],
        key="batch_csv",
    )

    if uploaded_file is None:

        clear_batch_results()

        st.info(
            "Upload a CSV file to start batch sentiment prediction."
        )

    else:

        st.caption(
            f"File: {uploaded_file.name} | "
            f"Size: {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        # Check file size before retrieving its full content.

        if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:

            clear_batch_results()

            st.error(
                f"File exceeds the maximum allowed size "
                f"of {MAX_UPLOAD_SIZE_MB} MB."
            )

        else:

            option_col1, option_col2 = st.columns(2)

            with option_col1:

                selected_encoding = st.selectbox(
                    "CSV Encoding",
                    options=SUPPORTED_ENCODINGS,
                    index=0,
                    key="batch_encoding",
                )

            with option_col2:

                selected_separator_label = st.selectbox(
                    "CSV Separator",
                    options=list(SUPPORTED_SEPARATORS.keys()),
                    index=0,
                    key="batch_separator",
                )

            selected_separator = SUPPORTED_SEPARATORS[
                selected_separator_label
            ]

            # Retrieve bytes only after the size check.

            file_bytes = uploaded_file.getvalue()

            # Include parsing settings in the result identity.

            file_signature = calculate_file_signature(
                file_bytes,
                selected_encoding,
                selected_separator,
            )

            if st.session_state.batch_signature != file_signature:

                st.session_state.batch_signature = file_signature
                st.session_state.batch_results = None

            try:

                # Read at most 5001 rows to detect whether the
                # maximum allowed row count has been exceeded.

                df = pd.read_csv(
                    io.BytesIO(file_bytes),
                    encoding=selected_encoding,
                    sep=selected_separator,
                    nrows=MAX_BATCH_ROWS + 1,
                )

            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeDecodeError,
                OSError,
                ValueError,
            ) as error:

                clear_batch_results()

                st.error(
                    f"Could not read the uploaded CSV file: {error}"
                )

                df = None

            if df is not None:

                if df.empty:

                    clear_batch_results()

                    st.warning(
                        "The uploaded CSV file contains no records."
                    )

                elif "review" not in df.columns:

                    clear_batch_results()

                    st.error(
                        "The CSV file must contain a column named 'review'."
                    )

                elif len(df) > MAX_BATCH_ROWS:

                    clear_batch_results()

                    st.error(
                        f"The CSV file exceeds the maximum allowed "
                        f"limit of {MAX_BATCH_ROWS} rows."
                    )

                else:

                    # Prevent overwriting columns supplied by the user.

                    output_columns = get_batch_output_columns()

                    conflicting_columns = [
                        column
                        for column in output_columns
                        if column in df.columns
                    ]

                    if conflicting_columns:

                        clear_batch_results()

                        st.error(
                            "The uploaded CSV contains column names "
                            "reserved for prediction results. "
                            "Please rename or remove these columns: "
                            + ", ".join(conflicting_columns)
                        )

                    else:

                        st.success(
                            f"{len(df)} rows detected."
                        )

                        st.subheader("📄 Dataset Preview")

                        st.dataframe(
                            df.head(10),
                            use_container_width=True,
                            hide_index=True,
                        )

                        st.info(
                            "Each valid review will be processed by "
                            "Logistic Regression, Naive Bayes, and Linear SVM."
                        )

                        if st.button(
                            "🚀 Predict Entire Dataset",
                            key="run_batch_prediction",
                        ):

                            result_df = df.copy()

                            for model_name in MODEL_OPTIONS.values():

                                result_df[
                                    f"{model_name} Prediction"
                                ] = None

                                result_df[
                                    f"{model_name} Confidence (%)"
                                ] = None

                            result_df["Processing Status"] = ""
                            result_df["Processing Error"] = ""

                            total_rows = len(result_df)

                            progress = st.progress(0)
                            status_text = st.empty()

                            predictors = {}
                            predictor_errors = {}

                            # Load each model once.

                            for model_key, model_name in MODEL_OPTIONS.items():

                                try:

                                    predictors[model_key] = load_predictor(
                                        model_key
                                    )

                                except Exception as error:

                                    predictor_errors[model_key] = str(error)

                            # Cache predictions for repeated normalized reviews.
                            # This avoids processing identical text multiple times.

                            prediction_cache = {}

                            # Process each row.

                            for position, (index, row) in enumerate(
                                result_df.iterrows(),
                                start=1,
                            ):

                                review_text = row["review"]

                                if not isinstance(review_text, str):

                                    result_df.at[
                                        index,
                                        "Processing Status"
                                    ] = "Skipped"

                                    result_df.at[
                                        index,
                                        "Processing Error"
                                    ] = "Review is not a text value."

                                    progress.progress(
                                        position / total_rows
                                    )

                                    continue

                                normalized_review = preprocess_text(
                                    review_text
                                )

                                if not normalized_review:

                                    result_df.at[
                                        index,
                                        "Processing Status"
                                    ] = "Skipped"

                                    result_df.at[
                                        index,
                                        "Processing Error"
                                    ] = "Review is empty after preprocessing."

                                    progress.progress(
                                        position / total_rows
                                    )

                                    continue

                                if normalized_review not in prediction_cache:

                                    cached_results = {}
                                    cached_errors = {}

                                    for model_key, model_name in MODEL_OPTIONS.items():

                                        if model_key not in predictors:

                                            cached_errors[model_key] = (
                                                predictor_errors.get(
                                                    model_key,
                                                    "Model unavailable.",
                                                )
                                            )

                                            continue

                                        try:

                                            raw_prediction = predictors[
                                                model_key
                                            ].predict(review_text)

                                            cached_results[model_key] = (
                                                validate_prediction_result(
                                                    raw_prediction
                                                )
                                            )

                                        except Exception as error:

                                            cached_errors[model_key] = str(
                                                error
                                            )

                                    prediction_cache[normalized_review] = {
                                        "results": cached_results,
                                        "errors": cached_errors,
                                    }

                                cached_entry = prediction_cache[
                                    normalized_review
                                ]

                                row_results = cached_entry["results"]
                                row_errors = cached_entry["errors"]

                                successful_predictions = 0

                                for model_key, model_name in MODEL_OPTIONS.items():

                                    if model_key not in row_results:
                                        continue

                                    prediction = row_results[model_key]

                                    result_df.at[
                                        index,
                                        f"{model_name} Prediction"
                                    ] = prediction["prediction"]

                                    result_df.at[
                                        index,
                                        f"{model_name} Confidence (%)"
                                    ] = prediction["confidence"]

                                    successful_predictions += 1

                                if successful_predictions == len(MODEL_OPTIONS):

                                    result_df.at[
                                        index,
                                        "Processing Status"
                                    ] = "Success"

                                elif successful_predictions > 0:

                                    result_df.at[
                                        index,
                                        "Processing Status"
                                    ] = "Partial Success"

                                else:

                                    result_df.at[
                                        index,
                                        "Processing Status"
                                    ] = "Failed"

                                error_messages = [
                                    f"{MODEL_OPTIONS[model_key]}: {error}"
                                    for model_key, error in row_errors.items()
                                ]

                                result_df.at[
                                    index,
                                    "Processing Error"
                                ] = " | ".join(error_messages)

                                progress.progress(
                                    position / total_rows
                                )

                                status_text.write(
                                    f"Processed {position} of {total_rows} rows."
                                )

                            progress.empty()
                            status_text.empty()

                            st.session_state.batch_results = result_df

                        # Display saved batch results.

                        batch_results = st.session_state.batch_results

                        if batch_results is not None:

                            st.divider()

                            st.subheader("📊 Prediction Results")

                            success_count = (
                                batch_results["Processing Status"] == "Success"
                            ).sum()

                            skipped_count = (
                                batch_results["Processing Status"] == "Skipped"
                            ).sum()

                            failed_count = (
                                batch_results["Processing Status"] == "Failed"
                            ).sum()

                            partial_count = (
                                batch_results["Processing Status"]
                                == "Partial Success"
                            ).sum()

                            metric1, metric2, metric3, metric4 = st.columns(4)

                            with metric1:
                                st.metric(
                                    "Total Reviews",
                                    len(batch_results),
                                )

                            with metric2:
                                st.metric(
                                    "Successful",
                                    int(success_count),
                                )

                            with metric3:
                                st.metric(
                                    "Skipped",
                                    int(skipped_count),
                                )

                            with metric4:
                                st.metric(
                                    "Failed / Partial",
                                    int(failed_count + partial_count),
                                )

                            st.dataframe(
                                batch_results,
                                use_container_width=True,
                                hide_index=True,
                            )

                            # Sanitize exported values without modifying
                            # the original in-memory results.

                            export_df = batch_results.copy()

                            export_df = export_df.apply(
                                lambda column: column.map(
                                    sanitize_csv_cell
                                )
                            )

                            export_df.columns = [
                                sanitize_csv_cell(str(column))
                                for column in export_df.columns
                            ]

                            csv_data = export_df.to_csv(
                                index=False
                            ).encode("utf-8-sig")

                            st.download_button(
                                "⬇️ Download Prediction Results",
                                data=csv_data,
                                file_name="sentiment_predictions.csv",
                                mime="text/csv",
                                use_container_width=True,
                            )


# =========================================================
# TAB 4: MODEL INFORMATION
# =========================================================

with tab_information:

    st.header("🧠 Machine Learning Models")

    st.caption(
        "Technical overview of the classification algorithms "
        "used in this project."
    )

    for model_key, details in MODEL_INFO.items():

        with st.expander(
            details["name"],
            expanded=True,
        ):

            st.markdown(
                f"**Description:** {details['description']}"
            )

            st.markdown(
                f"**Strengths:** {details['strengths']}"
            )

            st.markdown(
                f"**Algorithm Type:** {details['algorithm']}"
            )

            st.markdown(
                f"**Model File:** `models/{model_key}.pkl`"
            )

    st.divider()

    st.subheader("⚙️ Common NLP Pipeline")

    st.markdown(
        """
        All three classifiers use the same text-processing
        and feature-extraction approach:

        1. **Text Preprocessing:** Cleaning and normalizing
           movie review text.

        2. **TF-IDF Vectorization:** Converting text into
           numerical feature representations.

        3. **Machine Learning Classification:** Predicting
           whether a review is Positive or Negative.

        4. **Probability Estimation:** Returning class
           probability estimates for each prediction.
        """
    )

    st.info(
        "All models were trained and evaluated using "
        "the IMDb Movie Reviews dataset."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <p>Sentiment Analysis Engine | Natural Language Processing Project</p>
        <p>Built with Python, Scikit-Learn, TF-IDF and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)
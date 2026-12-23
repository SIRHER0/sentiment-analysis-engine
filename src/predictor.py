import joblib

from src.config import MODELS_DIR
from src.preprocessing import preprocess_text


MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Naive Bayes",
    "linear_svm": "Linear SVM",
}

VALID_LABELS = {"negative", "positive"}


class SentimentPredictor:

    def __init__(self, model_name="logistic_regression"):

        if model_name not in MODEL_NAMES:
            raise ValueError(
                f"Unsupported model: {model_name}. "
                f"Available models: {list(MODEL_NAMES)}"
            )

        self.model_name = model_name

        model_path = MODELS_DIR / f"{model_name}.pkl"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        self.pipeline = joblib.load(model_path)

        if not hasattr(self.pipeline, "predict"):
            raise TypeError(
                f"Loaded model does not support prediction: {model_path}"
            )

        if not hasattr(self.pipeline, "predict_proba"):
            raise TypeError(
                f"Model does not support probability estimation: {model_path}"
            )

        if not hasattr(self.pipeline, "steps") or len(self.pipeline.steps) < 2:
            raise TypeError(
                f"Loaded model does not contain a valid prediction pipeline: "
                f"{model_path}"
            )

        self.feature_transformer = self.pipeline[:-1]
        self.classifier = self.pipeline.steps[-1][1]

        if not hasattr(self.feature_transformer, "transform"):
            raise TypeError("Pipeline feature transformer is invalid.")

        if not hasattr(self.classifier, "predict"):
            raise TypeError("Pipeline classifier does not support prediction.")

        if not hasattr(self.classifier, "predict_proba"):
            raise TypeError(
                "Pipeline classifier does not support probability estimation."
            )

    def predict(self, review: str):

        if not isinstance(review, str):
            raise TypeError("Review must be a string.")

        review = preprocess_text(review)

        if not review:
            raise ValueError(
                "Review cannot be empty after preprocessing."
            )

        features = self.feature_transformer.transform([review])

        prediction = self.classifier.predict(features)[0]
        prediction = str(prediction).lower()

        if prediction not in VALID_LABELS:
            raise ValueError(
                f"Unexpected prediction label: {prediction}"
            )

        probabilities = self.classifier.predict_proba(features)[0]

        class_probabilities = {
            str(label).lower(): float(probability)
            for label, probability in zip(
                self.classifier.classes_,
                probabilities,
            )
        }

        if set(class_probabilities) != VALID_LABELS:
            raise ValueError(
                "Model returned an unexpected set of classes."
            )

        negative_probability = class_probabilities["negative"]
        positive_probability = class_probabilities["positive"]

        confidence = class_probabilities[prediction] * 100

        return {
            "model": MODEL_NAMES[self.model_name],
            "prediction": prediction.capitalize(),
            "confidence": round(confidence, 2),
            "probabilities": {
                "Negative": round(negative_probability * 100, 2),
                "Positive": round(positive_probability * 100, 2),
            },
        }
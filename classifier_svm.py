"""
SVM classifier for leaf species classification.
Uses features extracted from segmented leaf images.
"""
import os
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

import config


class LeafSVMClassifier:
    """SVM-based classifier for medicinal leaf species."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.svm = SVC(
            kernel=config.SVM_KERNEL,
            C=config.SVM_C,
            gamma=config.SVM_GAMMA,
            probability=True,
            random_state=42,
        )
        self.is_trained = False

    def train(self, X_train, y_train, grid_search=True):
        """
        Train the SVM classifier.

        Args:
            X_train: Feature matrix (N, D).
            y_train: Labels (N,).
            grid_search: Whether to perform hyperparameter tuning.
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)

        if grid_search:
            print("Performing grid search for SVM hyperparameters...")
            param_grid = {
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", "auto", 0.001, 0.01],
                "kernel": ["rbf", "poly"],
            }
            grid = GridSearchCV(
                SVC(probability=True, random_state=42),
                param_grid,
                cv=5,
                scoring="accuracy",
                n_jobs=-1,
                verbose=1,
            )
            grid.fit(X_scaled, y_train)
            self.svm = grid.best_estimator_
            print(f"Best parameters: {grid.best_params_}")
            print(f"Best CV accuracy: {grid.best_score_:.4f}")
        else:
            self.svm.fit(X_scaled, y_train)

        self.is_trained = True

        # Cross-validation score
        scores = cross_val_score(self.svm, X_scaled, y_train, cv=5, scoring="accuracy")
        print(f"Cross-validation accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

    def predict(self, X):
        """Predict class labels."""
        X_scaled = self.scaler.transform(X)
        return self.svm.predict(X_scaled)

    def predict_proba(self, X):
        """Predict class probabilities."""
        X_scaled = self.scaler.transform(X)
        return self.svm.predict_proba(X_scaled)

    def evaluate(self, X_test, y_test, class_names=None):
        """Evaluate the classifier and print metrics."""
        if class_names is None:
            class_names = config.LEAF_CLASSES

        predictions = self.predict(X_test)

        print("\n--- Classification Report ---")
        print(classification_report(y_test, predictions, target_names=class_names))

        print("\n--- Confusion Matrix ---")
        cm = confusion_matrix(y_test, predictions)
        print(cm)

        accuracy = np.mean(predictions == y_test)
        print(f"\nOverall Accuracy: {accuracy:.4f}")

        return accuracy, predictions

    def save(self, model_path=None, scaler_path=None):
        """Save model and scaler to disk."""
        if model_path is None:
            model_path = config.SVM_MODEL_PATH
        if scaler_path is None:
            scaler_path = config.SCALER_PATH

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.svm, model_path)
        joblib.dump(self.scaler, scaler_path)
        print(f"SVM model saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")

    def load(self, model_path=None, scaler_path=None):
        """Load model and scaler from disk."""
        if model_path is None:
            model_path = config.SVM_MODEL_PATH
        if scaler_path is None:
            scaler_path = config.SCALER_PATH

        self.svm = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.is_trained = True
        print(f"SVM model loaded from {model_path}")

"""Shared calibration step for the calibrated predictors (numbers_as_text_calibrated, attention_steering, llm_calibrated):
a two-parameter logistic fit P = sigmoid(a * logit(raw) + b), fitted on open people's labels at a fake cutoff.
Input: raw probabilities or logits and 0/1 labels (numpy arrays). Output: logit values, or [a, b]. Plain numpy, no torch."""
import numpy as np


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(z, y, steps=30) -> np.ndarray:
    """Logistic regression of y on z (slope and intercept) by Newton's method; returns [a, b]."""
    X, w = np.stack([z, np.ones_like(z)], 1), np.array([1.0, 0.0])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (p - y))
    return w

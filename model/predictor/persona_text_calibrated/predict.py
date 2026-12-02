"""Persona text, calibrated, no steering: the frozen base model reads the persona (write_persona) and answers yes/no per
category; the logit is calibrated on open people at a fake cutoff. It is attention_steering with alpha = 1 (the plain prompt),
so it is the control that steering is compared with. Input: data, write_persona. Output: test-people grid; attrs["cost"]."""
from model.predictor.attention_steering.predict import predict as steer


def predict(data, write_persona):
    return steer(data, write_persona, alpha=1.0)

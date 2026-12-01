"""Swap control for soft_token: the same training (true u on open people), but at prediction each person gets ANOTHER
person's purchase vector (fixed derangement, seed 0). If this scores like soft_token, the token carries no personal signal.
Training is repeated here (same seed, same data) because each run.py run is a separate process; this is the simplest honest way.
Input: data, write_persona (unused). Output: person × category grid, columns person, category, probability."""
from model.predictor.soft_token.predict import predict as soft_token


def predict(data, write_persona=None):
    return soft_token(data, write_persona, swap=True)

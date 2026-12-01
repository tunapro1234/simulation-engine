"""Swap control for soft_token: the same training (true u on acik persons), but at prediction each person gets ANOTHER
person's purchase vector (fixed derangement, seed 0). If this scores like soft_token, the token carries no personal signal.
Training is repeated here (same seed, same data) because each kos.py run is a separate process; this is the simplest honest way.
Input: veri, persona_yaz (unused). Output: person × category grid, columns kisi, kategori, olasilik."""
from model.tahminci.soft_token.tahmin import tahmin as soft_token


def tahmin(veri, persona_yaz=None):
    return soft_token(veri, persona_yaz, takas=True)

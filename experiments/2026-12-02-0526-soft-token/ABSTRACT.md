We expected the counts to work better as one trained virtual token than as text, because training fits the yes/no scale on open people.
Brier fell from 0.140 (numbers as text) to 0.096, so the hypothesis held, and it is the first base-model method to beat the shared rate (0.100).
It is still far behind LightGBM (0.083) and now predicts too low (mean 0.08, true 0.11), because it learned the rate of the earlier training window.
Next: check with the swap control that the token carries the person, then train longer or on more windows.

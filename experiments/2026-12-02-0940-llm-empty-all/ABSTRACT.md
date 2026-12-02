We expected Haiku with no persona to score at least 0.020 Brier worse than the constant, because with nothing known it guesses rates far too high.
It did: Brier 0.153 against 0.100 (+0.053 [+0.051, +0.055]); everyone gets the same prompt, so this arm is one answer, with a mean prediction of 0.29 against a true rate of 0.11.
The hypothesis held. It is worse than the 500-person run (0.132, mean of 5 answers) because a single answer carries its own noise; it serves as the parent for the persona arms.

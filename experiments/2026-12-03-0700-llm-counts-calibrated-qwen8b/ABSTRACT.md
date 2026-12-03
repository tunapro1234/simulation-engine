We expected a larger open base model (Qwen3-8B-Base instead of Qwen3-1.7B-Base, everything else as 1549) to rank people better, because in the 2 Dec push only model size moved ranking; we guessed 0.0839, 0.0012 below 1549.
It scored 0.0847, -0.0004 [-0.0006, -0.0003] against 1549: real but under the 0.001 bar, so the hypothesis failed.
The gain is small ranking only (DSC +0.0005 [+0.0003, +0.0008], pooled AUC +0.0021, top-10% +0.008), and AUC per category did not move (-0.0001 [-0.0024, +0.0024]); the calibrator leaned on the person's own past rate (alpha 0.5).
Against Haiku 1536 it is +0.0015 [+0.0011, +0.0018] worse and against LightGBM 1110 +0.0018 [+0.0011, +0.0023], both mostly ranking (AUC per category -0.013 and -0.021).
A frozen 8B reading the counts persona is still far from Haiku; next is the LoRA fine-tune of the same model on open people (0701), which tests whether training, not size, closes the ranking gap. 54 min on an AWS L4, 0.82 USD.

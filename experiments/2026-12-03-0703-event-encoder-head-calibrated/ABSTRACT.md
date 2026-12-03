We expected an event encoder with a small head and no LLM (the control for the User-LLM node 0702) to land about 0.001 worse than LightGBM 1110. It has 6 causal layers over each person's last 199 Amazon purchases and is pretrained on next-event prediction. It was trained with a linear head on 0701's open examples and calibrated like 0702.
It scored 0.0830, +0.0001 [-0.0004, +0.0006] against 1110. The run.py verdict (no more than 0.001 worse) held.
The named level check (upper end at most +0.0005) failed by 0.0001, so it is level on the point but not proven level.
It ranks better than LightGBM (AUC per category +0.0062 [+0.0023, +0.0103]) but is calibrated worse (MCB +0.0003 [+0.0001, +0.0005]).
Diagnostics, after the fact:
- against the LoRA 8B 0701: +0.0007 [+0.0003, +0.0010], with the same AUC per category (-0.0003, n.s.);
- against the frozen 8B 0700: -0.0017 [-0.0020, -0.0013], AUC per category +0.028.
So a 1.2 M-parameter encoder trained on 2,298 open people ranks within categories as well as the fine-tuned 8B, in 7 minutes on the local RTX 3060 at 0 USD. Pretraining took 387 s (loss 3.14 -> 2.39) and the head 25 s.
This raises 0702's bar: the LLM adds signal only if 0702 beats this control (its pre-registered check vs 0703).

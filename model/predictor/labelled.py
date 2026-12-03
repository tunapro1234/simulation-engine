"""Which open people a trained or calibrated predictor may learn labels from (M2, data efficiency).
data["labelled"] (setup "labelled"): None = all open people; {"n": n, "draw": d} = n open people drawn with seed d. The same
(n, d) gives the same people in every predictor (lightgbm, llm_calibrated), so their scores at that n are paired.
Only the labels (what they bought after the fake cutoff) are limited: features and own past rates read history, which every
open person has, so they still use all open people."""


def labelled(open_people, spec):
    if not spec:
        return open_people
    return open_people.sample(min(spec["n"], len(open_people)), random_state=spec.get("draw", 0))

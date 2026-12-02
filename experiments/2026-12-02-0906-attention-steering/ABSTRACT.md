We expected boosting the base model's attention to the persona (alpha 2 in layers 8-19), with the same calibration, to cut Brier by at least 0.002 against the unsteered persona text.
It did not: Brier 0.0937 against 0.0936 (+0.0001 [-0.0001, +0.0002]), and the top-10% hit rate fell slightly, 0.326 against 0.333.
The hypothesis failed, as the open trial hinted (AUC 0.669 vs 0.678, within noise): making the model look harder at the persona adds nothing it was not already reading.
For this 1.7B base model the persona tracks stay behind calibrated counts (0.0929) and LightGBM (0.0829); steering is not worth the GPU hours here.

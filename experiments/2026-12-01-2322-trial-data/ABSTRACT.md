A LightGBM trial run by the data layer to test the pipeline; not an official experiment, but it stays on record because experiment records are never deleted. The model learns from each person's past purchases and scored Brier 0.083 on all 4,521 people (constant: 0.100); category share error 0.010.

It ran before the open/test split and was scored on everyone; for a fair comparison use the LightGBM experiments with the split.

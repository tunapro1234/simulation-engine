We expected calibration to cut uncalibrated Haiku's Brier by at least 0.002 on the 500 test people of the model comparison, as it did by 0.0034 on all test people.
Brier fell from 0.0922 to 0.0888 (-0.0034 [-0.0047, -0.0019]) and the mean prediction from 0.151 to 0.114; it cost nothing new, all answers were cached.
The hypothesis held. The top-10% hit rate stayed 0.371 (base 0.114): calibration only rescales, it cannot reorder people; this is the base for the Sonnet node.

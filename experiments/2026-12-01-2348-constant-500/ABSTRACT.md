The constant prediction (11% for everyone and every category) scored on the same 500 test people as the LLM experiments. The LLM needs one call per person, so tonight it is limited to 500 people; to keep the comparison fair, the constant and LightGBM run on the same 500.

Result: Brier 0.101, very close to 0.100 on all test people, so the 500 represent the whole test group well. The interval is wider (0.092 to 0.110) because there are fewer people.

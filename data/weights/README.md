# Population weights

The Open E-Commerce sample is younger and more educated than US adults. `weights.py` gives each person a weight so that age, gender, household income and education match US adults (Census ACS 2022, 1-year, national).

## Sample vs US

| | sample | US adults |
|---|---|---|
| aged 25-34 | 36% | 17% |
| aged 65+ | 3% | 22% |
| bachelor's degree | 44% | 21% |
| household income $150k+ | 9% | 20% |

After weighting, age, gender and income match the US shares; education matches except "some high school or less" (46 people, about 1%; their weight hits the cap).

## Cost

Weights range from 0.02 to 5.6. The 4,521 people in the main data count like about 1,400 equally weighted people (effective sample size), so confidence intervals get wider.

## Effect on the question

The overall yes rate barely moves (11.3% → 11.4%). By category, books and screen protectors go down about 1 point, supplements and batteries go up 2-3 points: older people buy more of those.

## Limits

- The survey has no "some college" or "associate's degree" answer; those people likely picked "High school diploma or GED", so the ACS counts for them are added to that group.
- Income in ACS is per household; the survey asks household income of the respondent. Close but not the same population (households vs adults).
- Weights fix only these four traits. Online panel members can differ from other people with the same traits.
- The survey was filled in late 2022; ACS 2022 is from the same year.

## Use

```python
from weights import weights          # sys.path: data/weights
w = weights(data["kisiler"])         # Series aligned with the people table, mean 1
```

Raw files under `ham/` (not committed): `https://www2.census.gov/programs-surveys/acs/summary_file/2022/table-based-SF/data/1YRData/acsdt1y2022-<table>.dat` for tables b01001 (sex by age), b19001 (household income), b15001 (education by sex and age). No API key needed; api.census.gov now requires one.

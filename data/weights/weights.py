"""Population weights: make the Open E-Commerce survey sample look like US adults (ACS 2022, 1-year).
Input: a people table with the raw survey columns (Q-demos-age, Q-demos-gender, Q-demos-income, Q-demos-education).
Output: weights(people) -> Series indexed like `people`, mean 1. Method: raking (iterative proportional fitting) on four
margins; a person whose answer has no ACS match ("Prefer not to say", gender "Other") is left out of that margin only."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "ham"


def _us_row(table):
    """National estimates of one ACS table as {variable number: count}, e.g. {1: total, 2: ...}."""
    d = pd.read_csv(RAW / f"acsdt1y2022-{table}.dat", sep="|", index_col="GEO_ID").loc["0100000US"]
    return {int(c[-3:]): float(v) for c, v in d.items() if "_E" in c}


def targets():
    """US adult shares for each survey answer, keyed by survey column."""
    a = _us_row("b01001")  # sex by age; male 7-25, female 31-49 (18+ only)
    ages = {"18 - 24 years": (7, 10), "25 - 34 years": (11, 12), "35 - 44 years": (13, 14),
            "45 - 54 years": (15, 16), "55 - 64 years": (17, 19), "65 and older": (20, 25)}
    age = {k: sum(a[i] + a[i + 24] for i in range(lo, hi + 1)) for k, (lo, hi) in ages.items()}
    gender = {"Male": sum(a[i] for i in range(7, 26)), "Female": sum(a[i] for i in range(31, 50))}

    h = _us_row("b19001")  # household income
    incomes = {"Less than $25,000": (2, 5), "$25,000 - $49,999": (6, 10), "$50,000 - $74,999": (11, 12),
               "$75,000 - $99,999": (13, 13), "$100,000 - $149,999": (14, 15), "$150,000 or more": (16, 17)}
    income = {k: sum(h[i] for i in range(lo, hi + 1)) for k, (lo, hi) in incomes.items()}

    e = _us_row("b15001")  # sex by age by education, 18+; 5 age groups x (total + 7 levels) per sex
    level = lambda j: sum(e[s + 8 * g + j] for s in (3, 44) for g in range(5))  # j = 1..7; male block from 3, female from 44
    # The survey has no "some college" or "associate's" answer; we count those as high school.
    education = {"Some high school or less": level(1) + level(2), "High school diploma or GED": level(3) + level(4) + level(5),
                 "Bachelor's degree": level(6),
                 "Graduate or professional degree (MA, MS, MBA, PhD, JD, MD, DDS, etc)": level(7)}

    shares = lambda d: pd.Series(d) / sum(d.values())
    return {"Q-demos-age": shares(age), "Q-demos-gender": shares(gender),
            "Q-demos-income": shares(income), "Q-demos-education": shares(education)}


def weights(people, rounds=50, cap=5.0):
    """Raking weights, mean 1, capped near `cap` times the mean (cap, then rescale to mean 1) so a few people cannot dominate."""
    w, margins = np.ones(len(people)), targets()  # read the census files once
    for _ in range(rounds):
        for col, share in margins.items():
            answer = people[col].to_numpy()
            known = np.isin(answer, share.index)
            now = pd.Series(w[known]).groupby(answer[known]).sum()
            factor = (share * w[known].sum() / now).reindex(answer[known]).to_numpy()
            w[known] *= factor
        w = np.minimum(w / w.mean(), cap)
    return pd.Series(w / w.mean(), index=people.index, name="weight")


if __name__ == "__main__":
    people = pd.read_csv(Path(__file__).parents[1] / "open-ecommerce" / "ham" / "survey.csv")
    w = weights(people)
    for col, share in targets().items():
        sample = people[col].value_counts(normalize=True).reindex(share.index)
        weighted = w.groupby(people[col]).sum().reindex(share.index) / w[people[col].isin(share.index)].sum()
        print(pd.DataFrame({"sample": sample, "weighted": weighted, "US": share}).round(3), "\n")
    print("weights:", w.describe().round(2).to_dict(), "| effective n:", round(w.sum() ** 2 / (w ** 2).sum()))

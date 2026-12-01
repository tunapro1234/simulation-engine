"""Argyle "silicon sampling" persona: anket cevaplarını kısa birinci ağız cümlelere çevirir (Argyle ve ark. 2023).
Girdi: kisi (Open E-Commerce anket sütunları, örn. Q-demos-age), gecmis (kullanılmaz). Çıktı: "Racially, I am ..."
tarzı tanıtım, bir rol çerçevesinin içinde. Boş, "No" ya da "prefer not" cevabı cümleyi düşürür (makaledeki gibi)."""
import re

import pandas as pd

CUMLE = {  # sütun -> cümle; "{}" yoksa cümle yalnız cevap "Yes" ise yazılır
    "Q-demos-race": "Racially, I am {}.",
    "Q-demos-hispanic": "I am of Hispanic, Latino or Spanish origin.",
    "Q-demos-gender": "I describe my gender as {}.",
    "Q-demos-age": "My age group is {}.",
    "Q-demos-state": "I live in {}.",
    "Q-demos-education": "The highest education I completed is: {}.",
    "Q-demos-income": "My household income before taxes last year was {}.",
    "Q-amazon-use-hh-size": "The number of people in my household is {}.",
    "Q-amazon-use-howmany": "The number of people who order with my Amazon account is {}.",
    "Q-amazon-use-how-oft": "We order Amazon deliveries {}.",
    "Q-personal-diabetes": "Someone in my household has diabetes.",
    "Q-personal-wheelchair": "Someone in my household uses a wheelchair.",
    "Q-substance-use-cigarettes": "Someone in my household smokes cigarettes regularly.",
    "Q-substance-use-marijuana": "Someone in my household smokes marijuana regularly.",
    "Q-substance-use-alcohol": "Someone in my household drinks alcohol regularly.",
    "Q-life-changes": "In 2021, my household went through these changes: {}.",
}
KUCUK = ("Q-demos-gender", "Q-amazon-use-how-oft")  # cümle ortasında küçük harf
CERCEVE = ('In a survey, you described yourself in these words: "{}" You are this person, and you answer every '
           'question the way this person would.')


def cumleler(kisi) -> list:
    out = []
    for sutun, kalip in CUMLE.items():
        v = kisi.get(sutun)
        if v is None or pd.isna(v):
            continue
        v = re.sub(r"\s*,\s*(?!\d)", ", ", str(v).strip())
        if v.lower() in ("", "no") or v.lower().startswith("prefer not") or ("{}" not in kalip and v != "Yes"):
            continue
        v = v.lower() if sutun in KUCUK else v.replace("1 (just me!)", "1")
        out.append(kalip.format(v))
    return out


def yaz(kisi, gecmis) -> str:
    c = cumleler(kisi)
    return CERCEVE.format(" ".join(c)) if c else ""

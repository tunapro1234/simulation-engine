"""Demografi persona: kişinin anket satırını "soru: cevap" satırları olarak yazar (İngilizce).
Girdi: kisi (kisiler tablosundan bir satır; yalnız ETIKET'teki sütunlar yazılır), gecmis (kullanılmaz).
Çıktı: kısa profil metni. Anketteki 5 veri paylaşımı görüş sorusu demografi olmadığı için yazılmaz."""
import re

import pandas as pd

ETIKET = {  # Open E-Commerce 1.0 survey.csv sütunları (fields.csv sorularının kısa hali)
    "Q-demos-age": "Age group", "Q-demos-gender": "Gender", "Q-demos-race": "Race",
    "Q-demos-hispanic": "Hispanic, Latino or Spanish origin", "Q-demos-education": "Highest education completed",
    "Q-demos-income": "Household income before taxes, past 12 months", "Q-demos-state": "State",
    "Q-sexual-orientation": "Sexual orientation", "Q-amazon-use-hh-size": "Household size",
    "Q-amazon-use-howmany": "People using this Amazon account",
    "Q-amazon-use-how-oft": "How often the account orders Amazon deliveries",
    "Q-substance-use-cigarettes": "Someone in the household smokes cigarettes",
    "Q-substance-use-marijuana": "Someone in the household smokes marijuana",
    "Q-substance-use-alcohol": "Someone in the household drinks alcohol regularly",
    "Q-personal-diabetes": "Someone in the household has diabetes",
    "Q-personal-wheelchair": "Someone in the household uses a wheelchair",
    "Q-life-changes": "Life changes in 2021",
}


def yaz(kisi, gecmis) -> str:
    satirlar = []
    for sutun, etiket in ETIKET.items():
        deger = kisi.get(sutun)
        if pd.isna(deger) or str(deger).strip() == "":
            continue
        deger = re.sub(r"\s*,\s*(?!\d)", ", ", str(deger).strip())  # çoklu seçim "a,b" -> "a, b"; "$25,000" kalır
        satirlar.append(f"- {etiket}: {deger}")
    return "About this customer:\n" + "\n".join(satirlar) if satirlar else ""

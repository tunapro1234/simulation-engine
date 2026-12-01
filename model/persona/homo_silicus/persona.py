"""Homo silicus tarzı persona: "insansın" ön cümlesi + kişiyi tek cümlede tanımlayan bir donatım (Horton 2023;
Manning ve ark. 2025). Girdi: kisi (Open E-Commerce anket sütunları), gecmis (kullanılmaz). Çıktı: iki cümle.
Oyunlardaki sosyal tercih tipleri bu veride yok; tek cümle burada yaş, cinsiyet, eyalet, gelir ve sipariş sıklığından kurulur."""
import pandas as pd

ON_CUMLE = "You are a human being with all the cognitive biases and heuristics that come with it."
PARCA = {  # sütun -> cümle parçası; boş ya da "prefer not" cevabı parçayı düşürür
    "Q-demos-age": "aged {}",
    "Q-demos-state": "living in {}",
    "Q-demos-income": "with a household income of {} a year",
    "Q-amazon-use-how-oft": "whose household orders from Amazon {}",
}


def yaz(kisi, gecmis) -> str:
    cinsiyet = str(kisi.get("Q-demos-gender", "")).lower()
    bas = f"You are a {cinsiyet} American Amazon customer" if cinsiyet in ("female", "male") else \
        "You are an American Amazon customer"
    parcalar = [k.format(str(kisi[s]).lower() if s == "Q-amazon-use-how-oft" else kisi[s])
                for s, k in PARCA.items()
                if s in kisi and not pd.isna(kisi[s]) and not str(kisi[s]).lower().startswith("prefer not")]
    return f"{ON_CUMLE} {', '.join([bas] + parcalar)}."

"""LLM tahminci: her kişi için Claude'a tek soru sorar: "kesimden sonraki donem_gun günde şu kategorilerin her birinden en az bir alım yapma olasılığın ne?".
İstem = persona_yaz(kişi satırı, kişinin geçmişi) metni (boş olabilir) + soru; yanıt kategori -> olasılık JSON'u. Çağrı `claude -p` CLI ile (abonelik, API anahtarı yok).
Girdi: veri (kisiler, gecmis, kategoriler, kesim, donem_gun okunur; hedef okunmaz), persona_yaz. Çıktı: sütunlar kisi, kategori, olasilik.
kisiler'de `bolum` varsa yalnız `test` kişilerine sorulur: LLM ayar görmez, açık kişilere sormak boşa çağrı olur.
Bozuk/eksik yanıt: bir kez yeniden sorulur; yine olmazsa o kişinin tüm kategorileri sabit tahminin değerini alır ve sayısı ekrana yazılır."""
import hashlib, json, pathlib, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from model.tahminci.sabit.tahmin import tahmin as sabit_tahmin

MODEL = "claude-haiku-5-5"
PARALEL = 4
ONBELLEK = pathlib.Path(__file__).parent / "onbellek"  # aynı istem ikinci kez sorulmaz; depoya girmemeli
SISTEM = "You simulate a real US Amazon.com customer. Answer only with the JSON object requested, no other text."
KOMUT = ["claude", "-p", "--model", MODEL, "--effort", "low", "--output-format", "json", "--tools", "",
         "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "",
         "--settings", '{"language":"English"}', "--system-prompt", SISTEM]


def istem_yaz(persona, kategoriler, kesim, gun) -> str:
    kim = persona.strip() or "Nothing else is known about this customer."
    liste = "\n".join(f"- {k}" for k in kategoriler)
    return (f"About this customer:\n{kim}\n\n"
            f"For each product category below, give the probability (0 to 1) that this customer buys at least one "
            f"item in it on Amazon.com during the {gun} days starting {kesim:%B %d, %Y}.\n"
            f"Categories:\n{liste}\n\n"
            'Reply with one JSON object mapping each category name exactly as written to a number, e.g. {"name": 0.3}.')


def cagir(istem) -> str:
    """Tek `claude -p` çağrısı; boş klasörde koşar ki proje CLAUDE.md'si yüklenmesin."""
    with tempfile.TemporaryDirectory() as bos:
        r = subprocess.run(KOMUT, input=istem, capture_output=True, text=True, cwd=bos, timeout=300)
    zarf = json.loads(r.stdout)
    if zarf.get("is_error"):
        raise ValueError(zarf.get("result"))
    return zarf["result"]


def oku(metin, kategoriler) -> dict:
    """Yanıttaki ilk { ... son } arasını JSON okur; her kategori bulunmalı, değer [0, 1]'e kırpılır."""
    d = json.loads(metin[metin.index("{"): metin.rindex("}") + 1])
    return {k: min(1.0, max(0.0, float(d[k]))) for k in kategoriler}


def olasiliklar(istem, kategoriler):
    """Önce disk önbelleği; yoksa en çok iki deneme. İkisi de bozuksa None."""
    dosya = ONBELLEK / (hashlib.sha256((MODEL + SISTEM + istem).encode()).hexdigest() + ".json")
    if dosya.exists():
        return json.loads(dosya.read_text())
    for _ in range(2):
        try:
            sonuc = oku(cagir(istem), kategoriler)
        except (ValueError, KeyError, TypeError, subprocess.SubprocessError):
            continue
        ONBELLEK.mkdir(exist_ok=True)
        dosya.write_text(json.dumps(sonuc))
        return sonuc
    return None


def tahmin(veri, persona_yaz) -> pd.DataFrame:
    kisiler, gecmis, kategoriler = veri["kisiler"], veri["gecmis"], list(veri["kategoriler"])
    if "bolum" in kisiler:
        kisiler = kisiler[kisiler["bolum"] == "test"]
    gruplar = dict(tuple(gecmis.groupby("kisi")))
    istemler = {s["kisi"]: istem_yaz(persona_yaz(s, gruplar.get(s["kisi"], gecmis.iloc[:0])), kategoriler, veri["kesim"], veri["donem_gun"])
                for _, s in kisiler.iterrows()}
    tekil = list(dict.fromkeys(istemler.values()))  # aynı istem (ör. boş persona) yalnız bir kez sorulur
    with ThreadPoolExecutor(PARALEL) as havuz:
        yanitlar = dict(zip(tekil, havuz.map(lambda i: olasiliklar(i, kategoriler), tekil)))

    yedek = sabit_tahmin(veri)["olasilik"].iloc[0]
    satirlar, bozuk = [], 0
    for kisi, istem in istemler.items():
        y = yanitlar[istem]
        bozuk += y is None
        satirlar += [(kisi, k, y[k] if y else yedek) for k in kategoriler]
    if bozuk > len(istemler) / 10:  # kota dolması gibi toplu arıza: sessizce sabit tahmine dönme, dur (önbellek sayesinde yeniden koşu kaldığı yerden sürer)
        raise RuntimeError(f"llm tahminci: {bozuk}/{len(istemler)} kişide yanıt okunamadı")
    if bozuk:
        print(f"llm tahminci: {bozuk}/{len(istemler)} kişide yanıt okunamadı, sabit tahmin ({yedek:.3f}) kullanıldı")
    return pd.DataFrame(satirlar, columns=["kisi", "kategori", "olasilik"])

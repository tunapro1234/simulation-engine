"""One end-to-end run: data -> persona -> prediction -> world constraints -> score. Every run writes a new experiment folder.
Input: a short name and method names (folder names). Output: deneyler/YYYY-MM-DD-HHMM-<name>/ with deney.json, sonuc.json,
and istemler.json for LLM predictors. Scores only test people; the predictor predicts for everyone but never sees the target.
Example: .venv/bin/python kos.py sabit --veri open-ecommerce --degisen "..." ; after the run, write OZET.md by hand.
Not for trial runs: every call is a permanent experiment record. On failure the folder stays and the error is in deney.json."""
import argparse, datetime, importlib, json, pathlib, subprocess, traceback

KOK = pathlib.Path(__file__).parent
DENEYLER = KOK / "deneyler"


def ornek_kisi(veri, hedef, tablo, kisi):
    """The site's 'one person as an example': last purchases, the question, the probability per category and what really happened."""
    g = veri["gecmis"][veri["gecmis"]["kisi"] == kisi].tail(5)
    t = tablo[tablo["kisi"] == kisi].merge(hedef, on=["kisi", "kategori"])
    return {"son_alimlar": [{"tarih": f"{s.tarih:%Y-%m-%d}", "kategori": s.kategori, "fiyat": float(s.fiyat),
                             "baslik": str(s.baslik)[:48]} for s in g.itertuples()],
            "soru": f"Will they buy at least one item from this category in the {veri['donem_gun']} days after {veri['kesim']:%d %b %Y}?",
            "kategoriler": [{"kategori": s.kategori, "olasilik": float(s.olasilik), "aldi": int(s.aldi)}
                            for s in t.sort_values("olasilik", ascending=False).itertuples()]}


def istemler(veri, tablo, kisiler, persona_yaz, istem_yaz):
    """A few examples for the site's Prompt tab (LLM predictors only): the prompt sent and the probabilities returned for that person."""
    k, g = veri["kisiler"].set_index("kisi"), veri["gecmis"]
    return [{"istem": istem_yaz(persona_yaz(k.loc[[x]].reset_index().iloc[0], g[g["kisi"] == x]),
                                list(veri["kategoriler"]), veri["kesim"], veri["donem_gun"]),
             "cevap": tablo[tablo["kisi"] == x].set_index("kategori")["olasilik"].round(3).to_dict()} for x in kisiler]


def orneklem(kisiler, n):
    """Narrows the people: all open people stay (for tuning), plus the first n test people sorted by ID.
    This is the only place the sample is chosen; the same n gives the same people in every experiment."""
    test = sorted(kisiler.loc[kisiler["bolum"] == "test", "kisi"])[:n]
    return kisiler[(kisiler["bolum"] == "acik") | kisiler["kisi"].isin(test)].reset_index(drop=True)


def kos(ad, veri_adi, persona="taban", tahminci="sabit", kisitlar=None, degisen="", n_test=None):
    kisitlar = kisitlar or {}
    simdi = datetime.datetime.now()
    klasor = DENEYLER / f"{simdi:%Y-%m-%d-%H%M}-{ad}"
    klasor.mkdir(parents=True)
    deney = {"ad": klasor.name, "tarih": simdi.isoformat(timespec="seconds"), "veri": veri_adi, "persona": persona,
             "tahminci": tahminci, "kisitlar": kisitlar, "degisen": degisen, "n_test": n_test,
             "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=KOK,
                                      capture_output=True, text=True).stdout.strip()}
    try:
        veri = importlib.import_module(f"data.{veri_adi}.yukle").yukle()
        hedef = veri.pop("hedef")  # honesty rule: prediction code never gets the target
        if n_test:
            veri["kisiler"] = orneklem(veri["kisiler"], n_test)
        k = veri["kisiler"]
        test = list(k.loc[k["bolum"] == "test", "kisi"]) if "bolum" in k else list(k["kisi"])
        persona_yaz = importlib.import_module(f"model.persona.{persona}.persona").yaz
        uygula = importlib.import_module("model.dunya.dunya").uygula
        moduller = {t: importlib.import_module(f"model.tahminci.{t}.tahmin") for t in {tahminci, "sabit"}}
        tablo = {t: uygula(m.tahmin(veri, persona_yaz), kisitlar) for t, m in moduller.items()}  # the constant runs alongside every experiment
        tablo = {t: x[x["kisi"].isin(test)] for t, x in tablo.items()}
        hedef = hedef[hedef["kisi"].isin(test)]
        sonuc = importlib.import_module("verification.skor").skorla(tablo[tahminci], hedef, tablo["sabit"])
        sonuc["puan_kisileri"] = (f"test-{n_test}" if n_test else "test") if "bolum" in k else "hepsi"
        sonuc["ornek_kisi"] = ornek_kisi(veri, hedef, tablo[tahminci], test[0])
        (klasor / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))
        if hasattr(moduller[tahminci], "istem_yaz"):
            ornek = istemler(veri, tablo[tahminci], test[:3], persona_yaz, moduller[tahminci].istem_yaz)
            (klasor / "istemler.json").write_text(json.dumps(ornek, ensure_ascii=False, indent=1))
    except Exception:
        deney["hata"] = traceback.format_exc()
        raise
    finally:
        (klasor / "deney.json").write_text(json.dumps(deney, ensure_ascii=False, indent=1))
    return klasor, sonuc


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("ad")
    a.add_argument("--veri", required=True)
    a.add_argument("--persona", default="taban")
    a.add_argument("--tahminci", default="sabit")
    a.add_argument("--kisitlar", default="{}", help='JSON, e.g. {"stok": {"ABIS_BOOK": 100}}')
    a.add_argument("--n-test", type=int, help="only the first N test people (sorted by ID); open people always stay")
    a.add_argument("--degisen", default="", help="one sentence: what changed since the previous experiment")
    s = a.parse_args()
    klasor, sonuc = kos(s.ad, s.veri, s.persona, s.tahminci, json.loads(s.kisitlar), s.degisen, s.n_test)
    print(klasor)
    for olcut in ["brier", "dogruluk", "pay_hatasi"]:
        print(olcut, {k: round(v, 4) for k, v in sonuc[olcut].items()}, "| sabit:", round(sonuc["sabit"][olcut]["deger"], 4))

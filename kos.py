"""Uçtan uca tek koşu: veri -> persona -> tahmin -> dünya kısıtları -> puan. Her koşu yeni bir deney klasörü yazar.
Girdi: kısa ad ve yöntem adları (klasör adları). Çıktı: deneyler/YYYY-AA-GG-SSDD-<ad>/ altında deney.json, sonuc.json,
LLM'li tahmincide istemler.json. Puan yalnız test kişilerinde; tahminci herkese tahmin verir ama hedefi hiç görmez.
Örnek: .venv/bin/python kos.py sabit --veri open-ecommerce --degisen "..." ; koşudan sonra klasöre elle OZET.md yazılır.
Deneme koşusu için kullanılmaz: her çağrı kalıcı bir deney kaydıdır. Hata olursa klasör ve hata deney.json'da kalır."""
import argparse, datetime, importlib, json, pathlib, subprocess, traceback

KOK = pathlib.Path(__file__).parent
DENEYLER = KOK / "deneyler"


def ornek_kisi(veri, hedef, tablo, kisi):
    """Sitedeki 'bir kişi üzerinden örnek': son alımları, soru, her kategoride verilen olasılık ve gerçekte ne oldu."""
    g = veri["gecmis"][veri["gecmis"]["kisi"] == kisi].tail(5)
    t = tablo[tablo["kisi"] == kisi].merge(hedef, on=["kisi", "kategori"])
    return {"son_alimlar": [{"tarih": f"{s.tarih:%Y-%m-%d}", "kategori": s.kategori, "fiyat": float(s.fiyat),
                             "baslik": str(s.baslik)[:48]} for s in g.itertuples()],
            "soru": f"{veri['kesim']:%d.%m.%Y} sonrasındaki {veri['donem_gun']} günde bu kategoriden en az bir şey alacak mı?",
            "kategoriler": [{"kategori": s.kategori, "olasilik": float(s.olasilik), "aldi": int(s.aldi)}
                            for s in t.sort_values("olasilik", ascending=False).itertuples()]}


def istemler(veri, tablo, kisiler, persona_yaz, istem_yaz):
    """LLM'li tahmincide sitenin Prompt sekmesi için birkaç örnek: gönderilen istem ve o kişiye dönen olasılıklar."""
    k, g = veri["kisiler"].set_index("kisi"), veri["gecmis"]
    return [{"istem": istem_yaz(persona_yaz(k.loc[[x]].reset_index().iloc[0], g[g["kisi"] == x]),
                                list(veri["kategoriler"]), veri["kesim"], veri["donem_gun"]),
             "cevap": tablo[tablo["kisi"] == x].set_index("kategori")["olasilik"].round(3).to_dict()} for x in kisiler]


def orneklem(kisiler, n):
    """Puanlanacak kişileri daraltır: açık kişiler kalır (ayar için), test kişilerinden kimliğe göre sıralı ilk n'i.
    Örneklemi seçen tek yer burası; aynı n her deneyde aynı kişileri verir."""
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
        hedef = veri.pop("hedef")  # dürüstlük kuralı: tahmin kodu hedefi hiç eline almaz
        if n_test:
            veri["kisiler"] = orneklem(veri["kisiler"], n_test)
        k = veri["kisiler"]
        test = list(k.loc[k["bolum"] == "test", "kisi"]) if "bolum" in k else list(k["kisi"])
        persona_yaz = importlib.import_module(f"model.persona.{persona}.persona").yaz
        uygula = importlib.import_module("model.dunya.dunya").uygula
        moduller = {t: importlib.import_module(f"model.tahminci.{t}.tahmin") for t in {tahminci, "sabit"}}
        tablo = {t: uygula(m.tahmin(veri, persona_yaz), kisitlar) for t, m in moduller.items()}  # sabit her deneyde yan yana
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
    a.add_argument("--kisitlar", default="{}", help='JSON, örn. {"stok": {"ABIS_BOOK": 100}}')
    a.add_argument("--n-test", type=int, help="yalnız ilk N test kişisi (kimliğe göre sıralı); açık kişiler hep kalır")
    a.add_argument("--degisen", default="", help="bir cümleyle önceki deneye göre ne değişti")
    s = a.parse_args()
    klasor, sonuc = kos(s.ad, s.veri, s.persona, s.tahminci, json.loads(s.kisitlar), s.degisen, s.n_test)
    print(klasor)
    for olcut in ["brier", "dogruluk", "pay_hatasi"]:
        print(olcut, {k: round(v, 4) for k, v in sonuc[olcut].items()}, "| sabit:", round(sonuc["sabit"][olcut]["deger"], 4))

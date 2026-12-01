"""Uçtan uca tek koşu: veri -> persona -> tahmin -> dünya kısıtları -> puan. Her koşu yeni bir sürüm klasörü yazar.
Girdi: sürüm adı ve yöntem adları (klasör adları). Çıktı: surumler/vNNN-<ad>/surum.json ve sonuc.json.
Örnek: .venv/bin/python kos.py sabit --veri <veri-adi> --degisen "ilk sürüm: sabit tahmin"
Hata olursa klasör yine kalır; hata surum.json'a yazılır (sürüm numarası yeniden kullanılmaz)."""
import argparse, datetime, importlib, json, pathlib, subprocess, traceback

KOK = pathlib.Path(__file__).parent
SURUMLER = KOK / "surumler"


def kos(ad, veri_adi, persona="taban", tahminci="sabit", kisitlar=None, degisen=""):
    kisitlar = kisitlar or {}
    no = 1 + max([int(k.name[1:4]) for k in SURUMLER.glob("v[0-9][0-9][0-9]-*")], default=0)
    klasor = SURUMLER / f"v{no:03d}-{ad}"
    klasor.mkdir(parents=True)
    surum = {"ad": klasor.name, "tarih": datetime.datetime.now().isoformat(timespec="seconds"),
             "veri": veri_adi, "persona": persona, "tahminci": tahminci, "kisitlar": kisitlar, "degisen": degisen,
             "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=KOK,
                                      capture_output=True, text=True).stdout.strip()}
    try:
        veri = importlib.import_module(f"data.{veri_adi}.yukle").yukle()
        hedef = veri.pop("hedef")  # dürüstlük kuralı: tahmin kodu hedefi hiç eline almaz
        persona_yaz = importlib.import_module(f"model.persona.{persona}.persona").yaz
        uygula = importlib.import_module("model.dunya.dunya").uygula
        tablo = {t: uygula(importlib.import_module(f"model.tahminci.{t}.tahmin").tahmin(veri, persona_yaz), kisitlar)
                 for t in {tahminci, "sabit"}}  # sabit tahmin her sürümde yan yana koşar
        sonuc = importlib.import_module("verification.skor").skorla(tablo[tahminci], hedef, tablo["sabit"])
        (klasor / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1))
    except Exception:
        surum["hata"] = traceback.format_exc()
        raise
    finally:
        (klasor / "surum.json").write_text(json.dumps(surum, ensure_ascii=False, indent=1))
    return klasor, sonuc


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("ad")
    a.add_argument("--veri", required=True)
    a.add_argument("--persona", default="taban")
    a.add_argument("--tahminci", default="sabit")
    a.add_argument("--kisitlar", default="{}", help='JSON, örn. {"stok": {"Kitap": 100}}')
    a.add_argument("--degisen", default="", help="bir cümleyle bu sürümde ne değişti")
    s = a.parse_args()
    klasor, sonuc = kos(s.ad, s.veri, s.persona, s.tahminci, json.loads(s.kisitlar), s.degisen)
    print(klasor)
    for olcut in ["brier", "dogruluk", "pay_hatasi"]:
        print(olcut, {k: round(v, 4) for k, v in sonuc[olcut].items()}, "| sabit:", round(sonuc["sabit"][olcut]["deger"], 4))

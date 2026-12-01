"""Site üreteci: deneyler/ klasörlerinden ve depodaki belgelerden talp.tunapro.xyz'nin statik sayfalarını yazar.
Girdi: deneyler/*/deney.json, sonuc.json, (varsa) istemler.json ve OZET.md; model/, data/ altındaki kod ve .md dosyaları.
Çıktı: site/cikti/: deney başına <ad>.html (Özet), -sonuclar, -kod, (LLM'liyse) -prompt; yontemler, veri, dunya, zorluklar;
index.html = en yeni deneyin özeti. Koş: .venv/bin/python site/uret.py"""
import importlib, json, pathlib, shutil, subprocess, sys

KOK = pathlib.Path(__file__).parent.parent
sys.path[:0] = [str(KOK), str(KOK / "site")]
from md import cevir
from parca import cubuklar, deney_listesi, e, grafik, kabuk, kalibrasyon, kod_blogu, kpi, n, sekmeler

CIKTI = KOK / "site" / "cikti"
DEMOGRAFI = {"demografi", "argyle", "anthology", "homo_silicus"}  # anket cevaplarını kullanan persona yöntemleri
PARCALAR = [("veri", "Veri"), ("persona", "Persona"), ("tahminci", "Tahminci"), ("kisitlar", "Dünya"), ("puan", "Puan")]


def git_oku(commit, yol):
    r = subprocess.run(["git", "show", f"{commit}:{yol}"], cwd=KOK, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def docstring(metin):
    return " ".join(metin.split('"""')[1].split()) if metin.count('"""') >= 2 else ""


def ozet(d, onceki):
    s, degisen = d["sonuc"], {p for p, _ in PARCALAR[:4] if onceki and d[p] != onceki[p]}
    puan = lambda x: (x["sonuc"] or {}).get("puan_kisileri")
    degisen |= {"puan"} if onceki and puan(d) != puan(onceki) else set()
    notlar = ([f"Bu deneyde anket cevapları kullanıldı. Anket 2022 sonunda, kesimden (1 Tem 2022) sonra dolduruldu; gelir, hane ve sipariş sıklığı gibi cevaplar tahmin dönemini de kapsıyor."]
              if d["persona"] in DEMOGRAFI else []) + (["Puan tüm kişilerde (açık/test bölmesinden önceki deney)."]
                                                       if s and not str(s.get("puan_kisileri")).startswith("test") else [])
    akis = "".join(f'<li class="{"on" if p in degisen else ""}"><b>{ad}</b><small>{e(str(len(d[p])) + " kısıt" if p == "kisitlar" else d.get(p) or ({"test": "test kişileri", "hepsi": "tüm kişiler"}.get((s or {}).get("puan_kisileri"), f'{d.get("n_test")} test kişisi')))}</small></li>'
                   for p, ad in PARCALAR)
    g = f'<section class="panel md">{cevir(d["ozet"])}</section>' if d["ozet"] else '<p class="note"><span class="dot warn"></span> Özet bekliyor.</p>'
    g += "".join(f'<p class="note"><span class="dot warn"></span> {x}</p>' for x in notlar) + f'<section class="panel"><ol class="flow">{akis}</ol><p class="note">Mavi = bu deneyde değişen parça (bir önceki deneye göre; ilk deneyde hiçbiri).</p></section>'
    if not s:
        return g + f'<section class="panel"><h2>Koşu hata verdi</h2><pre>{e(d.get("hata", "sonuc.json yok"))}</pre></section>'
    f = s["sabite_gore_fark"]["brier"]
    ilk = s["grafik"].get("ilk_onda")
    return g + '<section class="kpis">' + kpi("Brier (küçük iyi)", n(s["brier"]["deger"]), "sabitin kendisi" if d["tahminci"] == "sabit" else f'sabit {n(s["sabit"]["brier"]["deger"])} · fark %95 {n(f["alt"])} – {n(f["ust"])}',
                                              "up" if f["ust"] < 0 else "down" if f["alt"] > 0 else "") \
        + kpi("Doğruluk", n(s["dogruluk"]["deger"]), f'%95: {n(s["dogruluk"]["alt"])} – {n(s["dogruluk"]["ust"])}') \
        + kpi("Kategori payı hatası", n(s["pay_hatasi"]["deger"]), f'sabit {n(s["sabit"]["pay_hatasi"]["deger"])}') \
        + (kpi("İlk %10'da alım", f'%{100 * ilk["model"]:.0f}', f'herkeste %{100 * ilk["taban"]:.0f}') if ilk else
           kpi("Kişi × kategori", f'{s["n_kisi"]} × {s["n_kategori"]}')) + "</section>"


def sonuclar(d, deneyler):
    s, g, parca = d["sonuc"], d["sonuc"]["grafik"], []
    if o := s.get("ornek_kisi"):
        alim = "".join(f'<li><span class="t">{e(a["kategori"])}<small>{e(a["baslik"])}</small></span><span class="s">{a["tarih"]} · ${a["fiyat"]:.2f}</span></li>' for a in o["son_alimlar"])
        bar = cubuklar([(k["kategori"], k["olasilik"], None, n(k["olasilik"], 2) + (' <span class="up">aldı</span>' if k["aldi"] else " almadı")) for k in o["kategoriler"]], olcek=1)
        parca.append(grafik("Bir kişi üzerinden örnek", f'<h3>Son alımları</h3><ul class="rows">{alim}</ul><h3>Soru: {e(o["soru"])}</h3>{bar}',
                            "Çubuk modelin bu test kişisine verdiği olasılık; sağda gerçekte ne olduğu. İyi model 'aldı' yazan satırları üste dizer."))
    if ilk := g.get("ilk_onda"):
        parca.append(grafik("Kime göndersem", cubuklar([("Modelin ilk %10'u", ilk["model"], None, f'%{100 * ilk["model"]:.0f}'),
                                                        ("Herkes", ilk["taban"], None, f'%{100 * ilk["taban"]:.0f}')]),
                            "Modelin en yüksek olasılık verdiği %10 kişi × kategoride gerçek alım oranı, herkesteki oranla yan yana. Fark ne kadar büyükse hedefleme o kadar işe yarar."))
    benzer = [x for x in reversed(deneyler) if x["sonuc"] and x["veri"] == d["veri"] and x["sonuc"].get("puan_kisileri") == s.get("puan_kisileri")]
    parca.append(grafik("Deneyler arası", cubuklar([(x["ad"][16:], x["sonuc"]["brier"]["deger"], None, n(x["sonuc"]["brier"]["deger"])) for x in benzer],
                                                     ref=s["sabit"]["brier"]["deger"]),
                        "Aynı veri ve aynı kişilerde Brier (kısa çubuk iyi). Kesikli çizgi sabit tahmin: çizginin solunda kalan deney sabitten iyi."))
    parca.append(grafik("Kategori başına alıcı payı", cubuklar([(k["kategori"], k["tahmin"], k["gercek"], f'{n(k["tahmin"], 2)} / {n(k["gercek"], 2)}') for k in g["kategori"]]),
                        "Mavi modelin beklediği alıcı payı, gri gerçek pay. İki çubuk eşitse nüfus düzeyinde doğru."))
    parca.append(grafik("Kalibrasyon", kalibrasyon(g["kalibrasyon"]),
                        "Tahminler 10 dilime bölündü; nokta dilimin ortalama tahmini ve gerçek oranı. Noktalar çapraz çizgideyse olasılıklar dürüst."))
    return "".join(parca)


def kod(d):
    yollar = [f"data/{d['veri']}/yukle.py", f"model/persona/{d['persona']}/persona.py", f"model/tahminci/{d['tahminci']}/tahmin.py",
              "model/dunya/dunya.py", "verification/skor.py", "kos.py"]
    return '<p class="note">Dosyalar deneyin commit\'indeki (' + d["commit"] + ') haliyle.</p>' + \
        "".join(kod_blogu(y, m) for y in yollar if (m := git_oku(d["commit"], y)))


def prompt(d):
    return "".join(f'<section class="panel"><h2>Örnek {i}</h2><pre class="istem">{e(x["istem"])}</pre>'
                   + cubuklar([(k, v, None, n(v, 2)) for k, v in x["cevap"].items()], olcek=1) + "</section>" for i, x in enumerate(d["istemler"], 1))


def yontemler():
    g = belgeler(["model/persona/YONTEMLER.md"])
    for grup, dosya in [("persona", "persona.py"), ("tahminci", "tahmin.py")]:
        g += f"<h2>{grup.capitalize()} yöntemleri</h2>"
        for yol in sorted((KOK / "model" / grup).glob(f"*/{dosya}")):
            metin = git_oku("HEAD", str(yol.relative_to(KOK)))
            if metin:
                g += f'<section class="panel"><h3>{yol.parent.name}</h3><p>{e(docstring(metin))}</p>{kod_blogu(str(yol.relative_to(KOK)), metin)}</section>'
    return g


def dunya():
    m = importlib.import_module("model.dunya.dunya")
    satir = lambda ad, k: (f'<li><span class="dot {"good" if "VARSAYIM" not in k["parametre"] else "warn" if "VERİDEN" in k["parametre"] else ""}"></span>'
                           f'<span class="t"><b>{e(ad)}</b> {e(k["ne"])}<small>Parametre: {e(k["parametre"])}<br>Basitleştirme: {e(k["basitlestirme"])}'
                           f'<br>Veriyle sınanır mı: {e(k["sinama"])}</small></span></li>')
    return (f'<p class="note">{e(docstring(git_oku("HEAD", "model/dunya/dunya.py")))}</p><p class="note"><span class="dot good"></span> veriden · '
            f'<span class="dot warn"></span> kısmen varsayım · <span class="dot"></span> varsayım</p><ul class="rows">'
            + "".join(satir(a, k) for a, k in m.KISITLAR.items()) + "</ul>" + kod_blogu("model/dunya/dunya.py", git_oku("HEAD", "model/dunya/dunya.py")))


def belgeler(yollar):
    return "".join(f'<section class="panel md"><p class="note"><code>{y}</code></p>{cevir((KOK / y).read_text())}</section>' for y in yollar if (KOK / y).exists())


if __name__ == "__main__":
    deneyler = []
    for k in sorted(KOK.glob("deneyler/*/deney.json"), reverse=True):
        d, oku = json.loads(k.read_text()), lambda ad: json.loads((k.parent / ad).read_text()) if (k.parent / ad).exists() else None
        d.update(sonuc=oku("sonuc.json"), istemler=oku("istemler.json"),
                 ozet=(k.parent / "OZET.md").read_text() if (k.parent / "OZET.md").exists() else "")
        deneyler.append(d)
    if CIKTI.exists():
        shutil.rmtree(CIKTI)  # silinen sayfa kalmasın
    CIKTI.mkdir()
    shutil.copy(KOK / "site/stil.css", CIKTI)
    shutil.copytree(KOK / "site/fonts", CIKTI / "fonts")
    yaz = lambda ad, baslik, aktif, govde, yan="": (CIKTI / ad).write_text(kabuk(baslik, aktif, govde, yan))
    for i, d in enumerate(deneyler):
        bas = f'<section class="head"><h1>{e(d["ad"])}</h1><p class="sub">{e(d["degisen"])}</p><p class="lede">{d["tarih"][:16].replace("T", " ")} · commit {d["commit"]}</p></section>'
        yan, onceki = deney_listesi(deneyler, d), (deneyler[i + 1] if i + 1 < len(deneyler) else None)
        sayfalar = [("", ozet(d, onceki))] + ([("-sonuclar", sonuclar(d, deneyler))] if d["sonuc"] else []) + [("-kod", kod(d))] + ([("-prompt", prompt(d))] if d["istemler"] else [])
        for ek, govde in sayfalar:
            yaz(f'{d["ad"]}{ek}.html', d["ad"], "index.html", bas + sekmeler(d, ek) + govde, yan)
    bos = '<section class="head"><h1>Henüz deney yok</h1><p class="sub">İlk uçtan uca koşu bitince burada görünecek.</p></section>'
    shutil.copy(CIKTI / f'{deneyler[0]["ad"]}.html', CIKTI / "index.html") if deneyler else yaz("index.html", "Deneyler", "index.html", bos)
    yaz("yontemler.html", "Yöntemler", "yontemler.html", '<section class="head"><h1>Yöntemler</h1></section>' + yontemler())
    yaz("veri.html", "Veri", "veri.html", '<section class="head"><h1>Veri</h1></section>' + belgeler(["data/README.md"] + [str(p.relative_to(KOK)) for p in sorted(KOK.glob("data/*/README.md"))]))
    yaz("dunya.html", "Dünya modeli", "dunya.html", '<section class="head"><h1>Dünya modeli</h1></section>' + dunya())
    yaz("zorluklar.html", "Zorluklar", "zorluklar.html", '<section class="head"><h1>Zorluklar</h1></section>' + belgeler([f"{k}/ZORLUKLAR.md" for k in ["data", "model", "verification"]]))
    print(len(deneyler), "deney,", len(list(CIKTI.glob("*.html"))), "sayfa yazıldı:", CIKTI)

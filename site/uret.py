"""Site generator: writes the static pages of talp.tunapro.xyz from the deneyler/ folders and the docs in the repo.
Input: deneyler/*/deney.json, sonuc.json, istemler.json (if any) and OZET.md; code and .md files under model/ and data/.
Output: site/cikti/: per experiment <name>.html (Summary), -sonuclar, -kod, -prompt (LLM only); yontemler, veri, dunya,
zorluklar; index.html = summary of the newest experiment. Run: .venv/bin/python site/uret.py"""
import importlib, json, pathlib, shutil, subprocess, sys

KOK = pathlib.Path(__file__).parent.parent
sys.path[:0] = [str(KOK), str(KOK / "site")]
from md import cevir
from parca import cubuklar, deney_listesi, e, grafik, kabuk, kalibrasyon, kod_blogu, kpi, n, sekmeler

CIKTI = KOK / "site" / "cikti"
DEMOGRAFI = {"demografi", "argyle", "anthology", "homo_silicus"}  # persona methods that use the survey answers
PARCALAR = [("veri", "Data"), ("persona", "Persona"), ("tahminci", "Predictor"), ("kisitlar", "World"), ("puan", "Score")]


def git_oku(commit, yol):
    r = subprocess.run(["git", "show", f"{commit}:{yol}"], cwd=KOK, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def docstring(metin):
    return " ".join(metin.split('"""')[1].split()) if metin.count('"""') >= 2 else ""


def ozet(d, onceki):
    s, degisen = d["sonuc"], {p for p, _ in PARCALAR[:4] if onceki and d[p] != onceki[p]}
    puan = lambda x: (x["sonuc"] or {}).get("puan_kisileri")
    degisen |= {"puan"} if onceki and puan(d) != puan(onceki) else set()
    notlar = ([f"This experiment uses survey answers. The survey was filled in late 2022, after the cutoff (1 Jul 2022); answers such as income, household size and order frequency also cover the predicted period."]
              if d["persona"] in DEMOGRAFI else []) + (["Scored on all people (experiment from before the open/test split)."]
                                                       if s and not str(s.get("puan_kisileri")).startswith("test") else [])
    akis = "".join(f'<li class="{"on" if p in degisen else ""}"><b>{ad}</b><small>{e(str(len(d[p])) + " constraints" if p == "kisitlar" else d.get(p) or ({"test": "test people", "hepsi": "all people"}.get((s or {}).get("puan_kisileri"), f'{d.get("n_test")} test people')))}</small></li>'
                   for p, ad in PARCALAR)
    g = f'<section class="panel md">{cevir(d["ozet"])}</section>' if d["ozet"] else '<p class="note"><span class="dot warn"></span> Summary pending.</p>'
    g += "".join(f'<p class="note"><span class="dot warn"></span> {x}</p>' for x in notlar) + f'<section class="panel"><ol class="flow">{akis}</ol><p class="note">Blue = the part that changed in this experiment (compared with the previous one; none in the first).</p></section>'
    if not s:
        return g + f'<section class="panel"><h2>The run failed</h2><pre>{e(d.get("hata", "no sonuc.json"))}</pre></section>'
    f = s["sabite_gore_fark"]["brier"]
    ilk = s["grafik"].get("ilk_onda")
    return g + '<section class="kpis">' + kpi("Brier (lower is better)", n(s["brier"]["deger"]), "this is the constant" if d["tahminci"] == "sabit" else f'constant {n(s["sabit"]["brier"]["deger"])} · difference 95% {n(f["alt"])} to {n(f["ust"])}',
                                              "up" if f["ust"] < 0 else "down" if f["alt"] > 0 else "") \
        + kpi("Accuracy", n(s["dogruluk"]["deger"]), f'95%: {n(s["dogruluk"]["alt"])} to {n(s["dogruluk"]["ust"])}') \
        + kpi("Category share error", n(s["pay_hatasi"]["deger"]), f'constant {n(s["sabit"]["pay_hatasi"]["deger"])}') \
        + (kpi("Bought in top 10%", f'{100 * ilk["model"]:.0f}%', f'everyone {100 * ilk["taban"]:.0f}%') if ilk else
           kpi("People × categories", f'{s["n_kisi"]} × {s["n_kategori"]}')) + "</section>"


def sonuclar(d, deneyler):
    s, g, parca = d["sonuc"], d["sonuc"]["grafik"], []
    if o := s.get("ornek_kisi"):
        alim = "".join(f'<li><span class="t">{e(a["kategori"])}<small>{e(a["baslik"])}</small></span><span class="s">{a["tarih"]} · ${a["fiyat"]:.2f}</span></li>' for a in o["son_alimlar"])
        bar = cubuklar([(k["kategori"], k["olasilik"], None, n(k["olasilik"], 2) + (' <span class="up">bought</span>' if k["aldi"] else " did not")) for k in o["kategoriler"]], olcek=1)
        parca.append(grafik("One person as an example", f'<h3>Their last purchases</h3><ul class="rows">{alim}</ul><h3>Question: {e(o["soru"])}</h3>{bar}',
                            "The bar is the probability the model gave this test person; on the right, what really happened. A good model puts the 'bought' rows on top."))
    if ilk := g.get("ilk_onda"):
        parca.append(grafik("Who should I target", cubuklar([("Model's top 10%", ilk["model"], None, f'{100 * ilk["model"]:.0f}%'),
                                                        ("Everyone", ilk["taban"], None, f'{100 * ilk["taban"]:.0f}%')]),
                            "Real purchase rate in the 10% of person × category cells the model ranks highest, next to the rate across everyone. The bigger the gap, the more useful the targeting."))
    benzer = [x for x in reversed(deneyler) if x["sonuc"] and x["veri"] == d["veri"] and x["sonuc"].get("puan_kisileri") == s.get("puan_kisileri")]
    parca.append(grafik("Across experiments", cubuklar([(x["ad"][16:], x["sonuc"]["brier"]["deger"], None, n(x["sonuc"]["brier"]["deger"])) for x in benzer],
                                                     ref=s["sabit"]["brier"]["deger"]),
                        "Brier on the same data and the same people (shorter bar is better). The dashed line is the constant prediction: an experiment left of the line beats it."))
    parca.append(grafik("Buyer share per category", cubuklar([(k["kategori"], k["tahmin"], k["gercek"], f'{n(k["tahmin"], 2)} / {n(k["gercek"], 2)}') for k in g["kategori"]]),
                        "Blue is the buyer share the model expects, grey the real share. Equal bars mean the model is right at population level."))
    parca.append(grafik("Calibration", kalibrasyon(g["kalibrasyon"]),
                        "Predictions are split into 10 bins; each dot is a bin's mean prediction and real rate. Dots on the diagonal mean honest probabilities."))
    return "".join(parca)


def kod(d):
    yollar = [f"data/{d['veri']}/yukle.py", f"model/persona/{d['persona']}/persona.py", f"model/tahminci/{d['tahminci']}/tahmin.py",
              "model/dunya/dunya.py", "verification/skor.py", "kos.py"]
    return '<p class="note">Files as they were at the experiment\'s commit (' + d["commit"] + ').</p>' + \
        "".join(kod_blogu(y, m) for y in yollar if (m := git_oku(d["commit"], y)))


def prompt(d):
    return "".join(f'<section class="panel"><h2>Example {i}</h2><pre class="istem">{e(x["istem"])}</pre>'
                   + cubuklar([(k, v, None, n(v, 2)) for k, v in x["cevap"].items()], olcek=1) + "</section>" for i, x in enumerate(d["istemler"], 1))


def yontemler():
    g = belgeler(["model/persona/YONTEMLER.md"])
    for grup, dosya in [("persona", "persona.py"), ("tahminci", "tahmin.py")]:
        g += f"<h2>{ {'persona': 'Persona', 'tahminci': 'Predictor'}[grup]} methods</h2>"
        for yol in sorted((KOK / "model" / grup).glob(f"*/{dosya}")):
            metin = git_oku("HEAD", str(yol.relative_to(KOK)))
            if metin:
                g += f'<section class="panel"><h3>{yol.parent.name}</h3><p>{e(docstring(metin))}</p>{kod_blogu(str(yol.relative_to(KOK)), metin)}</section>'
    return g


def dunya():
    m = importlib.import_module("model.dunya.dunya")
    satir = lambda ad, k: (f'<li><span class="dot {"good" if "VARSAYIM" not in k["parametre"] and "ASSUMPTION" not in k["parametre"] else "warn" if "VERİDEN" in k["parametre"] or "DATA" in k["parametre"] else ""}"></span>'
                           f'<span class="t"><b>{e(ad)}</b> {e(k["ne"])}<small>Parameter: {e(k["parametre"])}<br>Simplification: {e(k["basitlestirme"])}'
                           f'<br>Testable with the data: {e(k["sinama"])}</small></span></li>')
    return (f'<p class="note">{e(docstring(git_oku("HEAD", "model/dunya/dunya.py")))}</p><p class="note"><span class="dot good"></span> from data · '
            f'<span class="dot warn"></span> partly assumed · <span class="dot"></span> assumed</p><ul class="rows">'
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
        shutil.rmtree(CIKTI)  # no stale pages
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
    bos = '<section class="head"><h1>No experiments yet</h1><p class="sub">The first end-to-end run will show up here.</p></section>'
    shutil.copy(CIKTI / f'{deneyler[0]["ad"]}.html', CIKTI / "index.html") if deneyler else yaz("index.html", "Experiments", "index.html", bos)
    yaz("yontemler.html", "Methods", "yontemler.html", '<section class="head"><h1>Methods</h1></section>' + yontemler())
    yaz("veri.html", "Data", "veri.html", '<section class="head"><h1>Data</h1></section>' + belgeler(["data/README.md"] + [str(p.relative_to(KOK)) for p in sorted(KOK.glob("data/*/README.md"))]))
    yaz("dunya.html", "World model", "dunya.html", '<section class="head"><h1>World model</h1></section>' + dunya())
    yaz("zorluklar.html", "Difficulties", "zorluklar.html", '<section class="head"><h1>Difficulties</h1></section>' + belgeler([f"{k}/ZORLUKLAR.md" for k in ["data", "model", "verification"]]))
    print(len(deneyler), "experiments,", len(list(CIKTI.glob("*.html"))), "pages written:", CIKTI)

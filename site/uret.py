"""Site üreteci: surumler/ klasörlerinden talp.tunapro.xyz'nin statik sayfalarını yazar (sürüm başına bir sayfa).
Girdi: surumler/vNNN-*/surum.json ve sonuc.json. Çıktı: site/cikti/<sürüm>.html; index.html = en yeni sürüm.
Koş: .venv/bin/python site/uret.py   (JS yok; grafikler HTML çubuk ve satır içi SVG)"""
import html, json, pathlib, shutil, subprocess

KOK = pathlib.Path(__file__).parent.parent
CIKTI = KOK / "site" / "cikti"
e = html.escape


def n(x):
    return f"{x:.3f}".replace(".", ",")


def kpi(baslik, olcut, sonuc, kucuk_iyi):
    d, f = sonuc[olcut], sonuc["sabite_gore_fark"][olcut]
    iyi, kotu = (f["ust"] < 0, f["alt"] > 0) if kucuk_iyi else (f["alt"] > 0, f["ust"] < 0)
    renk = "up" if iyi else "down" if kotu else ""
    return (f'<div class="kpi"><h3>{baslik}</h3><div class="v">{n(d["deger"])}</div><div class="f">%95: {n(d["alt"])} – {n(d["ust"])}'
            f'<br><span class="{renk}">{n(f["deger"]) if f["deger"] < 0 else "+" + n(f["deger"])}</span> sabite göre</div></div>')


def cubuklar(satirlar):
    """satirlar: (etiket, mavi değer, gri değer ya da None). Çubuk boyu en büyük değere göre."""
    en = max(max(m, g or 0) for _, m, g in satirlar) or 1
    return "".join(
        f'<div class="satir"><span>{e(ad)}</span><div><i style="width:{100 * m / en:.1f}%"></i>'
        + (f'<i class="g" style="width:{100 * g / en:.1f}%"></i>' if g is not None else "")
        + f'</div><small>{n(m)}{"" if g is None else " / " + n(g)}</small></div>' for ad, m, g in satirlar)


def kalibrasyon(kutular):
    """Kare SVG: yatay tahmin, dikey gerçek; çapraz çizgi kusursuz tahmin, nokta büyüklüğü hücre sayısı."""
    x = lambda v: 40 + 260 * v
    y = lambda v: 300 - 260 * v
    en = max(k["n"] for k in kutular)
    noktalar = "".join(f'<circle class="nokta" cx="{x(k["tahmin"]):.1f}" cy="{y(k["gercek"]):.1f}" r="{3 + 9 * (k["n"] / en) ** .5:.1f}"/>'
                       for k in kutular)
    return (f'<svg viewBox="0 0 320 340" role="img" aria-label="Kalibrasyon"><line class="grid" x1="40" y1="300" x2="300" y2="300"/>'
            f'<line class="grid" x1="40" y1="40" x2="40" y2="300"/><line class="grid" x1="40" y1="300" x2="300" y2="40"/>{noktalar}'
            f'<text class="axis" x="40" y="320">0</text><text class="axis" x="300" y="320" text-anchor="end">tahmin 1</text>'
            f'<text class="axis" x="34" y="48" text-anchor="end">1</text><text class="axis" x="46" y="30">gerçek</text></svg>')


def kod(s):
    """Sürümde kullanılan dosyalar; önce sürümün commit'inden, yoksa diskteki hâlinden okunur."""
    parca = []
    for yol in [f"data/{s['veri']}/yukle.py", f"model/persona/{s['persona']}/persona.py",
                f"model/tahminci/{s['tahminci']}/tahmin.py", "model/dunya/dunya.py", "verification/skor.py", "kos.py"]:
        git = subprocess.run(["git", "show", f"{s['commit']}:{yol}"], cwd=KOK, capture_output=True, text=True)
        metin = git.stdout if git.returncode == 0 else (KOK / yol).read_text() if (KOK / yol).exists() else ""
        if metin:
            ozet = metin.split('"""')[1].split("\n")[0] if '"""' in metin else ""
            parca.append(f'<details><summary><code>{yol}</code> {e(ozet)}</summary><div class="body kod"><pre>{e(metin)}</pre></div></details>')
    return "".join(parca)


def sayfa(s, surumler):
    sonuc = s["sonuc"]
    yan = "".join(f'<a href="{x["ad"]}.html" class="{"on" if x is s else ""}"><b>{x["ad"]}</b>'
                  f'<small>{x["tarih"][:10]} · {e(x["tahminci"])} · {e(x["persona"])}</small></a>' for x in surumler)
    kisit = "".join(f"<li><span class='t'>{e(k)}<small>{e(json.dumps(v, ensure_ascii=False))}</small></span></li>"
                    for k, v in s["kisitlar"].items()) or "<li><span class='t'>Kısıt yok: talep aynen gerçekleşir.</span></li>"
    govde = f'''<section class="head"><h1><span class="dot {"good" if sonuc else "bad"}"></span>{s["ad"]}</h1>
<p class="sub">{e(s["degisen"])}</p><p class="lede">{s["tarih"][:16].replace("T", " ")} · commit {s["commit"]}</p></section>
<section class="panel"><ol class="flow"><li><b>Veri</b><small>{e(s["veri"])}</small></li><li><b>Persona</b><small>{e(s["persona"])}</small></li>
<li class="on"><b>Tahminci</b><small>{e(s["tahminci"])}</small></li><li><b>Dünya</b><small>{len(s["kisitlar"])} kısıt</small></li><li><b>Puan</b><small>sabitle yan yana</small></li></ol></section>'''
    if sonuc:
        gecmis = [(x["ad"], x["sonuc"]["brier"]["deger"], None) for x in reversed(surumler) if x["sonuc"]]
        govde += f'''<section class="kpis">{kpi("Brier (küçük iyi)", "brier", sonuc, True)}{kpi("Doğruluk", "dogruluk", sonuc, False)}
{kpi("Kategori payı hatası", "pay_hatasi", sonuc, True)}
<div class="kpi"><h3>Kişi × kategori</h3><div class="v">{sonuc["n_kisi"]} × {sonuc["n_kategori"]}</div><div class="f">alım oranı {n(sonuc["alim_orani"])}</div></div></section>
<section class="panel"><h2>Kategori başına alıcı payı <span class="meta">mavi tahmin · gri gerçek</span></h2>
<div>{cubuklar([(k["kategori"], k["tahmin"], k["gercek"]) for k in sonuc["grafik"]["kategori"]])}</div></section>
<section class="panel"><h2>Kalibrasyon <span class="meta">noktalar çizgideyse olasılıklar doğru</span></h2>
<div class="chart kare">{kalibrasyon(sonuc["grafik"]["kalibrasyon"])}</div></section>
<section class="panel"><h2>Sürümler arası Brier <span class="meta">küçük iyi</span></h2><div>{cubuklar(gecmis)}</div></section>'''
    else:
        govde += f'<section class="panel"><h2>Koşu hata verdi</h2><details open><summary>Hata</summary><div class="body kod"><pre>{e(s.get("hata", "sonuc.json yok"))}</pre></div></details></section>'
    govde += f'<section class="panel"><h2>Dünya kısıtları</h2><ul class="rows">{kisit}</ul></section><section class="panel"><h2>Kod</h2>{kod(s)}</section>'
    return f'''<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><meta name="robots" content="noindex"><title>talp · {s["ad"]}</title><link rel="stylesheet" href="stil.css"></head>
<body><header class="top"><span class="brand">simulation-engine</span><span class="meta">{len(surumler)} sürüm</span></header>
<main><div class="duzen"><nav class="yan"><h2>Sürümler</h2>{yan}</nav><div class="page">{govde}</div></div></main></body></html>'''


if __name__ == "__main__":
    surumler = []
    for klasor in sorted(KOK.glob("surumler/v[0-9][0-9][0-9]-*"), reverse=True):
        s = json.loads((klasor / "surum.json").read_text())
        s["sonuc"] = json.loads((klasor / "sonuc.json").read_text()) if (klasor / "sonuc.json").exists() else None
        surumler.append(s)
    CIKTI.mkdir(exist_ok=True)
    shutil.copy(KOK / "site" / "stil.css", CIKTI)
    shutil.copytree(KOK / "site" / "fonts", CIKTI / "fonts", dirs_exist_ok=True)
    for s in surumler:
        (CIKTI / f"{s['ad']}.html").write_text(sayfa(s, surumler))
    if surumler:
        shutil.copy(CIKTI / f"{surumler[0]['ad']}.html", CIKTI / "index.html")
    else:  # henüz koşu yok: boş durum sayfası
        (CIKTI / "index.html").write_text('<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta name="robots" content="noindex"><title>talp · sürüm yok</title><link rel="stylesheet" href="stil.css"><header class="top"><span class="brand">simulation-engine</span></header>'
            '<main><div class="page"><section class="head"><h1><span class="dot"></span>Henüz sürüm yok</h1><p class="sub">İlk uçtan uca koşu (v001, sabit tahmin) bitince burada görünecek.</p></section></div></main></html>')
    print(len(surumler), "sürüm sayfası yazıldı:", CIKTI)

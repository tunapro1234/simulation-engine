"""Site parçaları: sayfa kabuğu (ana başlık, deney listesi, sekmeler) ve grafikler (HTML çubuk, SVG kalibrasyon).
Girdi: hazır HTML parçaları ve sayılar. Çıktı: HTML metni. JS yok; grafikler sunucuda çizilir. Kullanan: site/uret.py."""
import html

e = html.escape
UST = [("index.html", "Deneyler"), ("yontemler.html", "Yöntemler"), ("veri.html", "Veri"),
       ("dunya.html", "Dünya modeli"), ("zorluklar.html", "Zorluklar")]


def n(x, basamak=3):
    return f"{x:.{basamak}f}".replace(".", ",")


def kabuk(baslik, aktif, govde, yan=""):
    """Her sayfanın çerçevesi. aktif: ana başlıktaki seçili bağlantı. yan: soldaki deney listesi (yalnız deney sayfalarında)."""
    ust = "".join(f'<a href="{h}" class="{"on" if h == aktif else ""}">{ad}</a>' for h, ad in UST)
    mobil = f'<details class="yan-mobil"><summary>Deneyler</summary><nav class="yan">{yan}</nav></details>'  # mobilde kapalı liste
    ic = f'<div class="duzen"><nav class="yan masa">{yan}</nav><div class="page">{mobil}{govde}</div></div>' if yan else f'<div class="page">{govde}</div>'
    return (f'<!doctype html><html lang="tr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<meta name="color-scheme" content="light"><meta name="robots" content="noindex"><title>{e(baslik)}</title>'
            f'<link rel="stylesheet" href="stil.css"></head><body><header class="top"><span class="brand">simulation-engine</span>'
            f'<nav class="ust">{ust}</nav></header><main>{ic}</main></body></html>')


def deney_listesi(deneyler, secili):
    """Solda tarihe göre gruplanmış deneyler (en yeni üstte)."""
    parca, gun = [], None
    for d in deneyler:
        if d["ad"][:10] != gun:
            gun = d["ad"][:10]
            parca.append(f"<h2>{gun}</h2>")
        eski = "" if str((d["sonuc"] or {}).get("puan_kisileri", "")).startswith("test") else " · eski bölme"
        parca.append(f'<a href="{d["ad"]}.html" class="{"on" if d is secili else ""}"><b>{e(d["ad"][16:])}</b>'
                     f'<small>{d["ad"][11:13]}:{d["ad"][13:15]} · {e(d["tahminci"])} · {e(d["persona"])}{eski}</small></a>')
    return "".join(parca)


def sekmeler(d, aktif):
    s = [("", "Özet"), ("-sonuclar", "Sonuçlar"), ("-kod", "Kod")] + ([("-prompt", "Prompt")] if d.get("istemler") else [])
    return '<nav class="sekme">' + "".join(f'<a href="{d["ad"]}{ek}.html" class="{"on" if ek == aktif else ""}">{ad}</a>'
                                           for ek, ad in s) + "</nav>"


def kpi(baslik, deger, alt="", sinif=""):
    return f'<div class="kpi"><h3>{baslik}</h3><div class="v">{deger}</div><div class="f {sinif}">{alt}</div></div>'


def cubuklar(satirlar, ref=None, olcek=None):
    """satirlar: (etiket, mavi değer, gri değer ya da None, sağdaki yazı). ref: tüm satırlarda kesikli dikey çizgi (ör. sabit tahmin).
    olcek: çubuğun tam boyu (olasılıkta 1); verilmezse en büyük değerin biraz üstü, böylece tek çubuk hiç tam dolmaz."""
    en = olcek or 1.15 * max([max(m, g or 0) for _, m, g, _ in satirlar] + [ref or 0]) or 1
    cizgi = f'<b class="ref" style="left:{100 * ref / en:.1f}%"></b>' if ref is not None else ""
    return "<div>" + "".join(
        f'<div class="satir"><span>{e(ad)}</span><div class="iz">{cizgi}<i style="width:{100 * m / en:.1f}%"></i>'
        + (f'<i class="g" style="width:{100 * g / en:.1f}%"></i>' if g is not None else "")
        + f'</div><small>{sag}</small></div>' for ad, m, g, sag in satirlar) + "</div>"


def kalibrasyon(kutular):
    """Kare SVG: yatay tahmin, dikey gerçek; çapraz çizgi kusursuz tahmin, nokta büyüklüğü hücre sayısı."""
    x = lambda v: 40 + 260 * v
    y = lambda v: 300 - 260 * v
    en = max(k["n"] for k in kutular)
    noktalar = "".join(f'<circle class="nokta" cx="{x(k["tahmin"]):.1f}" cy="{y(k["gercek"]):.1f}" r="{3 + 9 * (k["n"] / en) ** .5:.1f}"/>'
                       for k in kutular)
    return (f'<div class="chart kare"><svg viewBox="0 0 320 340" role="img" aria-label="Kalibrasyon">'
            f'<line class="grid" x1="40" y1="300" x2="300" y2="300"/><line class="grid" x1="40" y1="40" x2="40" y2="300"/>'
            f'<line class="grid" x1="40" y1="300" x2="300" y2="40"/>{noktalar}'
            f'<text class="axis" x="40" y="320">0</text><text class="axis" x="300" y="320" text-anchor="end">tahmin 1</text>'
            f'<text class="axis" x="34" y="48" text-anchor="end">1</text><text class="axis" x="46" y="30">gerçek</text></svg></div>')


def grafik(baslik, ic, okunur):
    """Bir grafik bölümü: başlık, grafik, altında tek cümle 'nasıl okunur'."""
    return f'<section class="panel"><h2>{baslik}</h2>{ic}<p class="note">{okunur}</p></section>'


def kod_blogu(yol, metin):
    ozet = metin.split('"""')[1].split("\n")[0] if metin.count('"""') >= 2 else ""
    return f'<details><summary><code>{e(yol)}</code> {e(ozet)}</summary><div class="body kod"><pre>{e(metin)}</pre></div></details>'

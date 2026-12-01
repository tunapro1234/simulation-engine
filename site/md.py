"""Tiny Markdown -> HTML converter to show README and ZORLUKLAR files on the site (so we add no dependency).
Input: Markdown text. Output: an HTML piece. Knows: headings, bullets, numbered items, tables, code blocks, paragraphs,
inline `code`, **bold**, [link](url). Anything else stays a plain paragraph."""
import html, re


def satir_ici(s):
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', s)


def cevir(metin):
    cikti, blok, tur = [], [], None  # tur (block type): p, ul, ol, tablo (table), kod (code)

    def kapat():
        nonlocal blok, tur
        if tur == "p":
            cikti.append("<p>" + satir_ici(" ".join(blok)) + "</p>")
        elif tur in ("ul", "ol"):
            cikti.append(f"<{tur}>" + "".join(f"<li>{satir_ici(x)}</li>" for x in blok) + f"</{tur}>")
        elif tur == "tablo":
            satirlar = [[h.strip() for h in x.strip("|").split("|")] for x in blok if not re.fullmatch(r"[\s|:-]+", x)]
            bas = "".join(f"<th>{satir_ici(h)}</th>" for h in satirlar[0])
            govde = "".join("<tr>" + "".join(f"<td>{satir_ici(h)}</td>" for h in s) + "</tr>" for s in satirlar[1:])
            cikti.append(f'<div class="tablo"><table><thead><tr>{bas}</tr></thead><tbody>{govde}</tbody></table></div>')
        elif tur == "kod":
            cikti.append("<pre>" + html.escape("\n".join(blok)) + "</pre>")
        blok, tur = [], None

    for satir in metin.splitlines():
        if tur == "kod":
            if satir.startswith("```"):
                kapat()
            else:
                blok.append(satir)
            continue
        if satir.startswith("```"):
            kapat(); tur = "kod"
        elif m := re.match(r"(#{1,4})\s+(.*)", satir):
            kapat(); n = min(len(m[1]) + 1, 4)
            cikti.append(f"<h{n}>{satir_ici(m[2])}</h{n}>")
        elif m := re.match(r"\s*[-*]\s+(.*)", satir):
            (kapat() if tur != "ul" else None); tur = "ul"; blok.append(m[1])
        elif m := re.match(r"\s*\d+\.\s+(.*)", satir):
            (kapat() if tur != "ol" else None); tur = "ol"; blok.append(m[1])
        elif satir.strip().startswith("|"):
            (kapat() if tur != "tablo" else None); tur = "tablo"; blok.append(satir.strip())
        elif not satir.strip():
            kapat()
        elif tur in ("ul", "ol") and satir.startswith(" "):
            blok[-1] += " " + satir.strip()  # continuation line of a bullet
        else:
            (kapat() if tur != "p" else None); tur = "p"; blok.append(satir.strip())
    kapat()
    return "\n".join(cikti)

"""Tiny Markdown -> HTML converter to show README and NOTES files on the site (so we add no dependency).
Input: Markdown text. Output: an HTML piece. Knows: headings, bullets, numbered items, tables, code blocks, paragraphs,
inline `code`, **bold**, [link](url). Anything else stays a plain paragraph."""
import html, re


def inline(s):
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', s)


def convert(text):
    out, block, kind = [], [], None  # kind (block type): p, ul, ol, table, code

    def close():
        nonlocal block, kind
        if kind == "p":
            out.append("<p>" + inline(" ".join(block)) + "</p>")
        elif kind in ("ul", "ol"):
            out.append(f"<{kind}>" + "".join(f"<li>{inline(x)}</li>" for x in block) + f"</{kind}>")
        elif kind == "table":
            rows = [[c.strip() for c in x.strip("|").split("|")] for x in block if not re.fullmatch(r"[\s|:-]+", x)]
            head = "".join(f"<th>{inline(c)}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
            out.append(f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
        elif kind == "code":
            out.append("<pre>" + html.escape("\n".join(block)) + "</pre>")
        block, kind = [], None

    for line in text.splitlines():
        if kind == "code":
            if line.startswith("```"):
                close()
            else:
                block.append(line)
            continue
        if line.startswith("```"):
            close(); kind = "code"
        elif m := re.match(r"(#{1,4})\s+(.*)", line):
            close(); n = min(len(m[1]) + 1, 4)
            out.append(f"<h{n}>{inline(m[2])}</h{n}>")
        elif m := re.match(r"\s*[-*]\s+(.*)", line):
            (close() if kind != "ul" else None); kind = "ul"; block.append(m[1])
        elif m := re.match(r"\s*\d+\.\s+(.*)", line):
            (close() if kind != "ol" else None); kind = "ol"; block.append(m[1])
        elif line.strip().startswith("|"):
            (close() if kind != "table" else None); kind = "table"; block.append(line.strip())
        elif not line.strip():
            close()
        elif kind in ("ul", "ol") and line.startswith(" "):
            block[-1] += " " + line.strip()  # continuation line of a bullet
        else:
            (close() if kind != "p" else None); kind = "p"; block.append(line.strip())
    close()
    return "\n".join(out)

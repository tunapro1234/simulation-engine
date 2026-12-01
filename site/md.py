"""Tiny Markdown -> HTML converter to show ABSTRACT, README and NOTES files on the site (so we add no dependency).
Input: Markdown text. Output: an HTML piece. Knows: headings, bullets, numbered items, tables, code blocks, paragraphs,
inline `code`, **bold**, [link](url). Anything else stays a plain paragraph."""
import html
import re


def inline(text):
    """Escapes the text, then turns `code`, **bold** and [link](url) into HTML."""
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', text)


def table(lines):
    """Markdown table lines -> HTML table; the first row is the header, separator rows (|---|) are dropped."""
    rows = []
    for line in lines:
        if re.fullmatch(r"[\s|:-]+", line):
            continue
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    head = "".join(f"<th>{inline(cell)}</th>" for cell in rows[0])
    body = ""
    for row in rows[1:]:
        body += "<tr>" + "".join(f"<td>{inline(cell)}</td>" for cell in row) + "</tr>"
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def convert(text):
    out = []
    block = []  # lines of the open block
    kind = None  # type of the open block: p, ul, ol, table, code

    def close():
        """Writes the open block to out and starts none."""
        nonlocal block, kind
        if kind == "p":
            out.append("<p>" + inline(" ".join(block)) + "</p>")
        elif kind in ("ul", "ol"):
            items = "".join(f"<li>{inline(x)}</li>" for x in block)
            out.append(f"<{kind}>{items}</{kind}>")
        elif kind == "table":
            out.append(table(block))
        elif kind == "code":
            out.append("<pre>" + html.escape("\n".join(block)) + "</pre>")
        block, kind = [], None

    def add(line, line_kind):
        """Adds a line to the open block, first closing it if it is of another kind."""
        nonlocal kind
        if kind != line_kind:
            close()
            kind = line_kind
        block.append(line)

    for line in text.splitlines():
        if kind == "code":
            if line.startswith("```"):
                close()
            else:
                block.append(line)
            continue
        heading = re.match(r"(#{1,4})\s+(.*)", line)
        bullet = re.match(r"\s*[-*]\s+(.*)", line)
        numbered = re.match(r"\s*\d+\.\s+(.*)", line)
        if line.startswith("```"):
            close()
            kind = "code"
        elif heading:
            close()
            level = min(len(heading[1]) + 1, 4)  # '#' becomes h2: the page already has an h1
            out.append(f"<h{level}>{inline(heading[2])}</h{level}>")
        elif bullet:
            add(bullet[1], "ul")
        elif numbered:
            add(numbered[1], "ol")
        elif line.strip().startswith("|"):
            add(line.strip(), "table")
        elif not line.strip():
            close()
        elif kind in ("ul", "ol") and line.startswith(" "):
            block[-1] += " " + line.strip()  # continuation line of a bullet
        else:
            add(line.strip(), "p")
    close()
    return "\n".join(out)

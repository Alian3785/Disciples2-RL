"""Shared offline player, artwork and packing utilities for March campaigns."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "mizrael-site" / "dist"


def bits(word, width, n=6):
    return [word >> (width*j) & ((1 << width)-1) for j in range(n)]


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


class Table:
    def __init__(self):
        self.items = []
        self.index = {}

    def add(self, item):
        key = encode(item)
        if key not in self.index:
            self.index[key] = len(self.items)
            self.items.append(item)
        return self.index[key]


def standalone(html, css, page, payload, output):
    # A standalone export has no neighbouring index. Only the numbered
    # mission folders created by the saga runner share a campaign summary.
    if page in ("seal", "saga") and output.name in ("replay.html","ordinary.html"):
        from saga_rules import NAMES
        mission = payload.get("mission", 1)
        if output.parent.name == f"{mission:02d}-{NAMES[mission-1]}":
            html = html.replace('class="top wrap"', 'class="top wrap campaign-top"', 1)
            html = html.replace('<nav aria-label="Разделы">', '''
  <a class="campaign-home" href="../index.html" title="Сводка саги и повторы всех миссий">
   <svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor"
        stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M8 5l-5 5 5 5 M3 10h14"/>
   </svg>Сводка<span> саги</span>
  </a>
  <nav aria-label="Разделы">''', 1)
    for f in sorted(TEMPLATE.glob("*.webp")):
        css = css.replace(f.name,"data:image/webp;base64,"+base64.b64encode(f.read_bytes()).decode())
    html = html.replace('<link rel="stylesheet" href="style.css">', "<style>"+css+"</style>")
    html = html.replace('<script src="data.js"></script>',"<script>window.FRONTIER="+encode(payload)+";</script>")
    js = "\n".join((ROOT / f"{component}_site.js").read_text("utf8") for component in ("march", page, "controls"))
    html = html.replace('<script src="app.js"></script>',"<script>"+js+"</script>")
    if '<script src="' in html or '<link rel="stylesheet"' in html:
        raise ValueError("Unexpected external dependencies")
    output.write_text(html, encoding="utf-8")
    print(output,output.stat().st_size,"bytes")

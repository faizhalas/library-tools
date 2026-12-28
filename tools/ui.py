"""Shared look and layout for every Coconut Libtool page.

Home.py builds the navigation from TOOLS and calls apply_theme() once per run;
each tool page calls tool_header() at its top and step() above each step.
Colours and fonts live in .streamlit/config.toml; this file adds the layout CSS.
"""
from __future__ import annotations

import base64
import html
import re
import sys
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"
RAW_IMAGES = "https://raw.githubusercontent.com/manika-lamba/library-tools/main/images/"
SITE = "https://www.coconut-libtool.com"
GITHUB = "https://github.com/manika-lamba/library-tools"
# The software version this app is; the website's How to cite section also lists the paper.
CITATION = (
    "Lamba, M., Santosa, F. A., Le, T., Wei, Y., & Tang, H. (2026, December 18). Coconut Libtool "
    "(Version 2.0.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25371573"
)
CITE_URL = f"{SITE}/start-analyzing#cite-h"


@dataclass(frozen=True)
class Tool:
    key: str
    title: str
    file: str          # the page script
    url_path: str      # kept as before, so old links and the website's embeds still work
    icon: str          # Material icon for the navigation
    image: str         # picture in images/
    group: str
    blurb: str
    reads: str


TOOLS: list[Tool] = [
    Tool("file-checker", "File Checker", "tool_pages/0 FileChecker.py", "FileChecker", ":material/fact_check:",
         "", "Start", "See which tools can read your file before you start.", "Any file"),
    Tool("keywords-stem", "Keywords Stem", "tool_pages/6 Keywords Stem.py", "Keywords_Stem", ":material/spellcheck:",
         "lemma.png", "Keywords", "Joins word forms, so libraries and library count as one keyword.", "Keywords"),
    Tool("bidirected", "Bidirected Network", "tool_pages/3 Bidirected Network.py", "Bidirected_Network", ":material/hub:",
         "bidirected.png", "Keywords", "Maps two-way links between keywords.", "Keywords"),
    Tool("sunburst", "Sunburst", "tool_pages/4 Sunburst.py", "Sunburst", ":material/donut_large:",
         "sunburst.png", "Keywords", "Shows any columns as nested rings, such as type, source and year.", "Any columns"),
    Tool("burst", "Burst Detection", "tool_pages/5 Burst Detection.py", "Burst_Detection", ":material/trending_up:",
         "burst.png", "Keywords", "Spots terms that rise fast over time.", "Any text, year"),
    Tool("topic-modeling", "Topic Modeling", "tool_pages/2 Topic Modeling.py", "Topic_Modeling", ":material/category:",
         "topicmodeling.png", "Text", "Groups texts into themes with LDA, Biterm or BERTopic.", "Any text"),
    Tool("scattertext", "Scattertext", "tool_pages/1 Scattertext.py", "Scattertext", ":material/scatter_plot:",
         "scattertext.png", "Text", "Compares the words two groups of texts use.", "Title, abstract"),
    Tool("sentiment", "Sentiment Analysis", "tool_pages/7 Sentiment Analysis.py", "Sentiment_Analysis", ":material/mood:",
         "sentiment.png", "Text", "Scores the emotional tone of each text.", "Any text"),
    Tool("shifterator", "Shifterator", "tool_pages/8 Shifterator.py", "Shifterator", ":material/compare_arrows:",
         "shifterator.png", "Text", "Shows which words shift between two sets of texts.", "Any text"),
    Tool("wordcloud", "WordCloud", "tool_pages/9 WordCloud.py", "WordCloud", ":material/cloud:",
         "wordcloud.png", "Text", "Draws the words that appear most often.", "Any text"),
]
TOOL = {t.key: t for t in TOOLS}
GROUP_LABELS = {"Keywords": "Keyword tools", "Text": "Text tools"}


# ---------------------------------------------------------------- pictures
def image(name: str) -> str:
    """A picture from images/: the local file when it is there, else the copy on GitHub."""
    local = IMAGES / name
    return str(local) if local.exists() else RAW_IMAGES + name


@lru_cache(maxsize=64)
def data_uri(name: str) -> str:
    """A picture for HTML blocks: inlined from images/, else its GitHub address."""
    local = IMAGES / name
    if not local.exists():
        return RAW_IMAGES + name
    kind = {"png": "png", "jpg": "jpeg", "jpeg": "jpeg", "svg": "svg+xml"}[local.suffix[1:].lower()]
    return f"data:image/{kind};base64," + base64.b64encode(local.read_bytes()).decode()


# ---------------------------------------------------------------- navigation
def navigation(home_view):
    """The top navigation: Home and File Checker, then the tools in two menus."""
    home = st.Page(home_view, title="Home", icon=":material/home:", url_path="", default=True)
    page = {t.key: st.Page(t.file, title=t.title, icon=t.icon, url_path=t.url_path) for t in TOOLS}
    sections = {"": [home, page["file-checker"]]}
    for group, label in GROUP_LABELS.items():
        sections[label] = [page[t.key] for t in TOOLS if t.group == group]
    return st.navigation(sections, position="top")


# ---------------------------------------------------------------- theme
CSS = """
<style>
/* layout: a readable width, room under the top bar */
[data-testid="stMainBlockContainer"] { max-width: 1240px; padding: 6rem 2rem 4rem; }
@media (max-width: 640px) { [data-testid="stMainBlockContainer"] { padding: 5rem 1rem 3rem; } }
[data-testid="stHeader"] { background: rgba(247, 249, 250, .96); border-bottom: 1px solid #dfe6e9; }
h1, h2, h3 { letter-spacing: -0.02em; }

/* page header of each tool */
.cl-head { display: grid; grid-template-columns: 72px minmax(0, 1fr); gap: 20px; align-items: center; margin: 0 0 8px; }
.cl-head img { width: 72px; height: 72px; border-radius: 16px; background: #fff; border: 1px solid #dfe6e9; padding: 6px; object-fit: contain; }
.cl-head__eyebrow { font-size: 13px; font-weight: 500; color: #0d7480; margin: 0 0 2px; }
.cl-head h1 { font-size: 2.4rem; line-height: 1.08; margin: 0; padding: 0; }
.cl-head p.cl-head__lead { margin: 6px 0 0; color: #4c5a61; font-size: 1.05rem; }
.cl-head__meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.cl-chip { display: inline-flex; align-items: center; height: 26px; padding: 0 10px; border-radius: 999px; font-size: 13px;
           background: #e3eef0; color: #0b5f69; font-weight: 500; }
.cl-chip--plain { background: #ecf0f2; color: #3c4a51; }
@media (max-width: 640px) { .cl-head { grid-template-columns: minmax(0, 1fr); gap: 12px; align-items: start; } .cl-head img { width: 52px; height: 52px; border-radius: 12px; }
                            .cl-head h1 { font-size: 1.8rem; }
                            .cl-step { flex-wrap: wrap; row-gap: 4px; } .cl-step small { flex-basis: 100%; margin-left: 40px; }
                            .cl-group { flex-direction: column; align-items: flex-start; gap: 2px; } }

/* numbered steps */
.cl-step { display: flex; align-items: baseline; gap: 12px; margin: 28px 0 6px; }
.cl-step b { display: inline-grid; place-items: center; min-width: 28px; height: 28px; border-radius: 50%; background: #0d7480; color: #fff;
             font: 500 14px/1 'Funnel Sans', sans-serif; transform: translateY(-2px); }
.cl-step span { font: 500 1.35rem/1.2 'Funnel Display', sans-serif; letter-spacing: -0.01em; }
.cl-step small { color: #5d6b72; font-size: 14px; margin-left: 4px; }

/* the upload box */
[data-testid="stFileUploaderDropzone"] { background: #fff; border: 1.5px dashed #8fbcc2; border-radius: 14px; padding: 22px 20px; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: #0d7480; background: #f4fafa; }

/* guides and tabs */
[data-testid="stExpander"] details { background: #fff; border-radius: 12px; }
[data-testid="stExpander"] summary p { font-weight: 500; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 28px; flex-wrap: wrap; row-gap: 4px; }
[data-testid="stTabs"] button[data-baseweb="tab"] { padding: 10px 2px; }

/* requirement tables */
.cl-table { width: 100%; border-collapse: collapse; font-size: 15px; background: #fff; border-radius: 10px; overflow: hidden; margin: 4px 0 12px; }
.cl-table th { text-align: left; font-weight: 500; color: #5d6b72; font-size: 13px; padding: 10px 14px; background: #f1f5f6; border-bottom: 1px solid #dfe6e9; }
.cl-table td { padding: 10px 14px; border-bottom: 1px solid #e8eef0; vertical-align: top; }
.cl-table tr:last-child td { border-bottom: 0; }
.cl-table td:first-child { font-weight: 500; }

/* tool cards on the home page */
[class*="st-key-card-"] { background: #fff; border-radius: 16px; padding: 18px 18px 12px; transition: transform .2s ease, box-shadow .2s ease;
                          border: 1px solid #dfe6e9; height: 100%; }
[class*="st-key-card-"]:hover { transform: translateY(-2px); box-shadow: 0 14px 30px -18px rgba(31, 48, 56, .35); border-color: #c4d3d8; }
[class*="st-key-card-"] img { border-radius: 10px; }
.cl-card__t { font: 500 1.2rem/1.2 'Funnel Display', sans-serif; margin: 2px 0 4px; letter-spacing: -0.01em; }
.cl-card__b { color: #4c5a61; font-size: 15px; margin: 0 0 8px; min-height: 2.8em; }
[class*="st-key-card-"] [data-testid="stPageLink"] a { padding-left: 0; }
[class*="st-key-card-"] [data-testid="stPageLink"] p { color: #0d7480; font-weight: 500; }

/* home hero */
.cl-hero { padding: 8px 0 12px; }
.cl-hero__eyebrow { color: #0d7480; font-weight: 500; font-size: 14px; margin: 0 0 10px; }
.cl-hero h1 { font-size: clamp(2.2rem, 4.2vw, 3.6rem); line-height: 1.04; margin: 0; padding: 0; max-width: 16ch; }
.cl-hero p.cl-hero__lead { font-size: 1.15rem; color: #3c4a51; max-width: 60ch; margin: 14px 0 0; }
.cl-hero p.cl-hero__note { font-size: 0.95rem; color: #5d6b72; max-width: 60ch; margin: 10px 0 0; }
.cl-group { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; margin: 30px 0 4px; }
.cl-group h2 { font-size: 1.6rem; margin: 0; padding: 0; }
.cl-group span { color: #5d6b72; font-size: 15px; }

/* footer line */
.cl-foot { margin-top: 56px; padding-top: 20px; border-top: 1px solid #dfe6e9; color: #5d6b72; font-size: 14px; display: flex; flex-wrap: wrap; gap: 6px 22px; }
.cl-foot a { color: #3c4a51; }
</style>
"""


def apply_theme() -> None:
    st.html(CSS)


# ---------------------------------------------------------------- page parts
def tool_header(key: str) -> None:
    """The top of a tool page: its picture, name, what it does and what it reads."""
    t = TOOL[key]
    pic = f'<img src="{data_uri(t.image)}" alt="">' if t.image else f'<img src="{data_uri("logo-mark.png")}" alt="">'
    eyebrow = "Start here" if t.group == "Start" else GROUP_LABELS[t.group][:-1]
    st.html(
        f'<div class="cl-head">{pic}<div>'
        f'<p class="cl-head__eyebrow">{html.escape(eyebrow)}</p>'
        f'<h1>{html.escape(t.title)}</h1>'
        f'<p class="cl-head__lead">{html.escape(t.blurb)}</p>'
        f'<div class="cl-head__meta"><span class="cl-chip">Reads: {html.escape(t.reads)}</span>'
        f'<span class="cl-chip cl-chip--plain">Uploads are erased after 60 minutes</span></div>'
        f'</div></div>'
    )


def step(n: int, title: str, note: str = "") -> None:
    """A numbered step label, such as 1 Upload your file."""
    small = f"<small>{html.escape(note)}</small>" if note else ""
    st.html(f'<div class="cl-step"><b>{n}</b><span>{html.escape(title)}</span>{small}</div>')


def footer() -> None:
    st.html(
        f'<div class="cl-foot"><span>Coconut Libtool · free and open source</span>'
        f'<a href="{SITE}" target="_blank">coconut-libtool.com</a>'
        f'<a href="{SITE}/information/tutorial" target="_blank">Tutorial</a>'
        f'<a href="{SITE}/information/data-privacy" target="_blank">Data privacy</a>'
        f'<a href="{GITHUB}" target="_blank">Source code</a>'
        f'<a href="{CITE_URL}" target="_blank">How to cite</a></div>'
    )


# ---------------------------------------------------------------- requirement tables
def grid_table(text: str) -> None:
    """Render an ASCII grid table (+----+----+ borders) as an HTML table.

    A cell whose bottom border is open (| instead of -) runs into the next row, as in the
    original tables, so it is drawn once with a rowspan."""
    lines = [ln.strip() for ln in text.strip("\n").splitlines() if ln.strip()]
    border = lines[0]
    cuts = [i for i, ch in enumerate(border) if ch == "+"]
    spans = list(zip(cuts, cuts[1:]))
    rows, current = [], None
    for ln in lines[1:]:
        if ln[0] == "+" or set(ln) <= set("+-|="):
            if current is not None:
                closed = [ln[a + 1:b].strip("|").strip() != "" and set(ln[a + 1:b]) <= set("-=") for a, b in spans]
                rows.append((current, closed))
                current = None
            continue
        cells = [ln[a + 1:b] if b <= len(ln) else ln[a + 1:] for a, b in spans]
        current = [c.strip() for c in cells] if current is None else [
            (p + " " + c.strip()).strip() for p, c in zip(current, cells)]
    if not rows:
        st.code(text, language=None)
        return
    header, data = rows[0][0], rows[1:]
    # merge open-bottomed cells downwards
    ncol = len(spans)
    span = [[1] * ncol for _ in data]
    keep = [[True] * ncol for _ in data]
    for c in range(ncol):
        r = 0
        while r < len(data):
            top = r
            while r < len(data) - 1 and not data[r][1][c]:
                r += 1
                keep[r][c] = False
                data[top][0][c] = (data[top][0][c] + " " + data[r][0][c]).strip()
            span[top][c] = r - top + 1
            r += 1
    out = ['<table class="cl-table"><thead><tr>']
    out += [f"<th>{html.escape(h)}</th>" for h in header]
    out.append("</tr></thead><tbody>")
    for i, (cells, _) in enumerate(data):
        out.append("<tr>")
        for c, val in enumerate(cells):
            if keep[i][c]:
                rs = f' rowspan="{span[i][c]}"' if span[i][c] > 1 else ""
                text_ = html.escape(re.sub(r"\s+", " ", val))
                out.append(f"<td{rs}>{text_}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    st.html("".join(out))


# ---- NLTK loading -------------------------------------------------------------------
_NLTK_LOCK = threading.Lock()


def load_nltk() -> None:
    """Import NLTK once, safely, before any tool page runs.

    If an earlier import of NLTK was cut off part-way, Python keeps the half-loaded
    package and every later `import nltk` fails until the server restarts. This clears
    the broken pieces and imports NLTK again. A lock keeps two visitors from loading it
    at once.
    """
    with _NLTK_LOCK:
        try:
            import nltk

            nltk.data.path  # missing on a half-loaded package
        except Exception:
            for name in [m for m in sys.modules if m == "nltk" or m.startswith("nltk.")]:
                del sys.modules[name]
            import nltk  # noqa: F401

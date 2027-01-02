"""Two visitors who upload files with the same name must never see each other's data."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "tool_pages").glob("*.py"))


def csv(tag: str) -> bytes:
    rows = "\n".join(
        f"{tag} study {i},{tag} text about libraries {i},{tag}key; shared,{2018 + i},{tag}journal,Article,{i}"
        for i in range(6)
    )
    return ("Title,Abstract,Author Keywords,Year,Source title,Document Type,Cited by\n" + rows).encode()


@pytest.mark.parametrize("page", ["6 Keywords Stem.py", "4 Sunburst.py"])
def test_same_file_name_does_not_mix_visitors(visitor, page):
    alice, bob = visitor(f"tool_pages/{page}"), visitor(f"tool_pages/{page}")
    alice.upload("export.csv", csv("alice"))
    bob.upload("export.csv", csv("bob"))
    alice.rerun()
    assert "alice" in alice.text()
    assert "bob" not in alice.text()
    assert "bob" in bob.text() and "alice" not in bob.text()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_cache_is_private_to_one_visitor(page):
    calls = re.findall(r"@st\.cache_data(\([^)]*\))?", page.read_text())
    assert [c for c in calls if 'scope="session"' not in c] == []


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_no_uploaded_data_is_printed_to_the_server_log(page):
    assert not re.search(r"^\s*print\(", page.read_text(), re.M)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_no_result_is_written_to_a_shared_file(page):
    shared = r"(write_image|save_html|open|st\.image)\(\s*(fig,\s*|vis,\s*)?['\"][^'\"/]+\.(png|html|csv)['\"]"
    assert not re.search(shared, page.read_text())


def failures(page) -> list[str]:
    """Error boxes, leaving out the standing note that only English is supported."""
    return [e.value for e in page.app.error if "only offer English" not in e.value]


def test_burst_detection_still_draws_its_chart(visitor):
    rows = []
    for year in range(2008, 2024):
        rows += [f"t,libraries study methods people reading,{year}"] * 10
        rows += [f"t,robots robots robots,{year}"] * (30 if 2015 <= year <= 2017 else 1)
    page = visitor("tool_pages/5 Burst Detection.py")
    page.upload("export.csv", ("Title,Abstract,Year\n" + "\n".join(rows)).encode())
    assert failures(page) == []
    assert page.app.get("imgs"), [w.value for w in page.app.warning]


def test_lda_still_draws_its_map(visitor):
    topics = ["library", "ocean", "music", "robot"] * 10
    rows = "\n".join(f"t{i},{w} model data study number {i}" for i, w in enumerate(topics))
    page = visitor("tool_pages/2 Topic Modeling.py")
    page.upload("export.csv", ("Title,Abstract\n" + rows).encode())
    method = next(s for s in page.app.selectbox if "pyLDA" in s.options)
    page.do(method.select("pyLDA").run)
    submit = [b for b in page.app.button if "ubmit" in b.label]
    if submit:
        page.do(submit[0].click().run)
    assert failures(page) == []
    assert page.app.get("iframe")
    assert "Download image" in [b.label for b in page.app.get("download_button")]

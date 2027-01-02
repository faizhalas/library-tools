"""Test helpers: run a page as one of several separate visitors."""
import itertools
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import streamlit.testing.v1.local_script_runner as lsr  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

_ids = itertools.count(1)


class Visitor:
    """One browser session. AppTest gives every session the same id, so set our own."""

    def __init__(self, page: str):
        self.id = f"visitor-{next(_ids)}"
        self.app = AppTest.from_file(str(ROOT / page), default_timeout=120)
        self.do(self.app.run)

    def do(self, action):
        original = lsr.LocalScriptRunner.__init__
        visitor_id = self.id

        def patched(runner, *args, **kwargs):
            original(runner, *args, **kwargs)
            runner._session_id = visitor_id

        lsr.LocalScriptRunner.__init__ = patched
        try:
            return action()
        finally:
            lsr.LocalScriptRunner.__init__ = original

    def upload(self, name: str, data: bytes, mime: str = "text/csv"):
        self.do(self.app.file_uploader[0].upload(name, data, mime).run)

    def rerun(self):
        self.do(self.app.run)

    def text(self) -> str:
        frames = [d.value.to_csv() for d in self.app.dataframe]
        words = [m.value for m in [*self.app.markdown, *self.app.subheader]]
        options = [str(o) for s in self.app.selectbox for o in s.options]
        return "\n".join(frames + words + options)


@pytest.fixture
def visitor():
    return Visitor

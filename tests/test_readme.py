"""The README title matches the paper, and no relative link in the docs is dead."""
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN_TEX = os.environ.get("VITRO_PAPER_TEX")  # the paper source, if you have it


def test_title_matches_paper():
    if not MAIN_TEX or not Path(MAIN_TEX).exists():
        pytest.skip("paper source not available")
    tex = re.search(r"\\title\{(.*?)\}\s*$", Path(MAIN_TEX).read_text(), re.S | re.M).group(1)
    paper = re.sub(r"\s+", " ", tex.replace("\\\\", " ")).strip()
    h1 = re.search(r"<h1[^>]*>(.*?)</h1>", (ROOT / "README.md").read_text(), re.S).group(1)
    assert h1.strip() == paper


def test_relative_links_exist():
    for md in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = md.read_text()
        for link in re.findall(r"\]\(([^)\s]+)\)|(?:href|src)=\"([^\"]+)\"", text):
            target = (link[0] or link[1]).split("#")[0]
            if target and not re.match(r"[a-z]+:", target):
                assert (md.parent / target).exists(), f"{md.name}: {target}"

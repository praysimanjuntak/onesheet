"""The guides are split over several files, and release kits cut sections out of them."""

import re
from pathlib import Path

import pytest

from sources import guide

PAGES = [Path("README.md"), *sorted(Path("docs").glob("*.md"))]


def anchors(page):
    headings = re.findall(r"(?m)^#{1,4} (.+)$", page.read_text())
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("page", PAGES, ids=str)
def test_internal_links_lead_somewhere(page):
    dead = []
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
        if re.match(r"\w+:", target):
            continue
        path, _, anchor = target.partition("#")
        file = page.parent / path if path else page
        if not file.exists() or anchor and anchor not in anchors(file):
            dead.append(target)
    assert not dead


def test_a_section_keeps_its_links_inside_a_kit():
    text = guide("Find sheet switches")
    assert "](results/" in text and "](../" not in text
    assert "Export fitting patches" not in text
    with pytest.raises(KeyError):
        guide("No such section")

"""A markdown heading with no body is still text.

FOCUS.md keeps its house rules as `# ` lines. The parser treated each as a
heading and, because the next line was also a heading, threw the sentence
away. Search then could not find `≤6 行` even though the file on disk has it.
"""
from __future__ import annotations

from pathlib import Path

from core.kb import chunk_sections, parse_file


def test_consecutive_hash_lines_stay_in_the_chunks(tmp_path: Path):
    path = tmp_path / "FOCUS.md"
    path.write_text(
        "# FOCUS — title\n"
        "# 规则：≤6 行正文；每个 agent session 开始必读；heartbeat 每日核对。\n"
        "# 单一写者原则：改这里等于改全 mesh 的注意力。\n"
        "\n"
        "NOW: 主轨是履历事实和接单草稿。\n",
        encoding="utf-8",
    )
    parsed = parse_file(str(path))
    blob = "\n".join(s["title"] + "\n" + s["text"] for s in parsed["sections"])
    assert "≤6 行正文" in blob
    assert "单一写者" in blob
    assert "履历事实" in blob
    chunks = "\n".join(c["text"] for c in chunk_sections(parsed["sections"]))
    assert "≤6 行正文" in chunks


def test_a_heading_with_a_paragraph_is_not_replaced_by_the_heading(tmp_path: Path):
    path = tmp_path / "note.md"
    path.write_text(
        "# Title\n"
        "\n"
        "The body of the section is long enough to be the thing we keep.\n",
        encoding="utf-8",
    )
    parsed = parse_file(str(path))
    texts = [s["text"] for s in parsed["sections"]]
    assert any("long enough" in t for t in texts)
    assert not any(t == "Title" and "long enough" not in t for t in texts)

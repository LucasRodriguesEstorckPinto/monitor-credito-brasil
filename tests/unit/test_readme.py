from pathlib import Path

import pytest

from credit_monitor.readme import render_blocks, replace_blocks

ROOT = Path(__file__).parents[2]


def test_replaces_only_the_generated_block() -> None:
    text = "antes\n<!-- gerado:achados -->\nvelho\n<!-- /gerado:achados -->\ndepois\n"

    assert replace_blocks(text, {"achados": r"novo \1"}) == (
        "antes\n<!-- gerado:achados -->\nnovo \\1\n<!-- /gerado:achados -->\ndepois\n"
    )


def test_missing_marker_is_an_error() -> None:
    with pytest.raises(ValueError, match="achados"):
        replace_blocks("sem marcador", {"achados": "novo"})


def test_versioned_readme_matches_the_versioned_results() -> None:
    readme = (ROOT / "README.md").read_text()

    assert replace_blocks(readme, render_blocks(ROOT / "reports")) == readme

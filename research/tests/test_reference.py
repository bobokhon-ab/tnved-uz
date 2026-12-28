import pytest

from research.common import paths, reference as R

pytestmark = pytest.mark.skipif(not (paths.REFERENCE / "codes.csv").exists(), reason="no reference package")


def test_reference():
    assert len(R.all_codes()) == 12813
    c = "0101210000"
    assert R.name(c) == "чистопородные племенные животные"
    assert R.heading(c) == "0101" and R.chapter(c) == "01" and R.section(c) == "I"
    assert R.chapter_notes(c).startswith("Примечание")
    if (paths.REFERENCE / "explanations.csv").exists():  # explanation texts are not released
        assert R.heading_explanation(c) and R.chapter_explanation("01")
    assert R.name("0000000000") is None and R.chapter_notes("00") == ""
    assert set(R.notes_for_code(c)) == {"section", "chapter"}
    assert all(x.startswith("0101") for x in R.codes_in("0101"))

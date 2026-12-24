import pytest

from app.core import (
    RetrievedChunk,
    citation_errors,
    reciprocal_rank_fusion,
    split_text,
)


def test_split_text_preserves_metadata_and_overlap() -> None:
    text = "one two three four five six seven eight nine ten"
    chunks = split_text(text, "notes.md", "abc", size=18, overlap=5, page=2)

    assert len(chunks) > 1
    assert all(chunk.filename == "notes.md" and chunk.page == 2 for chunk in chunks)
    assert all(chunk.file_hash == "abc" for chunk in chunks)
    assert chunks[0].text.split()[-1] in chunks[1].text.split()


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_split_text_rejects_invalid_chunk_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("text", "a.txt", "hash", size, overlap)


def test_reciprocal_rank_fusion_combines_ranked_lists() -> None:
    ranking = reciprocal_rank_fusion(["a", "b"], ["b", "c"])

    assert ranking[0][0] == "b"
    assert {item for item, _ in ranking} == {"a", "b", "c"}


def test_citation_errors_reject_unknown_and_unsupported_citations() -> None:
    sources = [RetrievedChunk("1", "The archive opened in 1998 in London.", "history.txt", 1)]

    assert citation_errors("The archive opened in 1998 [1].", sources) == []
    assert citation_errors("The bridge was built in Tokyo [1].", sources)
    assert any("does not match" in error for error in citation_errors("Moon rocks are blue [2].", sources))


def test_empty_answer_has_no_citation_error() -> None:
    assert citation_errors("", []) == []

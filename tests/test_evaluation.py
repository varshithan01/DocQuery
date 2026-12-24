from evaluation.run_evaluation import (
    SOURCES,
    StrategyMetrics,
    citation_sentence_counts,
    format_markdown_table,
    is_relevant,
    load_questions,
    rank_of_first_hit,
)


def test_strategy_counts_searches_for_answerable_and_unanswerable_questions() -> None:
    metrics = StrategyMetrics("Vector only", answerable=24, unanswerable=6)
    metrics.search_ms.extend([1.0] * 30)
    metrics.reciprocal_ranks.extend([1.0] * 24)

    assert metrics.as_dict()["search_questions_measured"] == 30


def test_evaluation_set_has_30_unique_questions_and_unanswerables() -> None:
    questions = load_questions()

    assert len(questions) == 30
    assert len({question.id for question in questions}) == 30
    assert sum(question.answer is None for question in questions) == 6
    assert {question.document for question in questions} == set(SOURCES)


def test_relevance_uses_expected_evidence_terms() -> None:
    assert is_relevant(
        "The fourth planet from the Sun is Mars.", ("mars", "fourth", "sun")
    )
    assert is_relevant("Earth's tilt is 23.4 degrees.", ("23.4", "degrees"))
    assert not is_relevant(
        "Jupiter is the largest planet.", ("mars", "fourth", "sun")
    )


def test_reciprocal_rank_uses_first_evidence_match() -> None:
    sources = [
        {"text": "Jupiter is the largest planet."},
        {"text": "Mars is the fourth planet from the Sun."},
    ]

    assert rank_of_first_hit(sources, ("mars", "fourth", "sun")) == 2


def test_citation_sentence_counts_require_known_supporting_source() -> None:
    sources = [{"citation": 1, "text": "Mars has two moons, Phobos and Deimos."}]

    assert citation_sentence_counts("Mars has two moons [1].", sources) == (1, 1)
    assert citation_sentence_counts("Earth has three moons [2].", sources) == (0, 1)


def test_table_never_substitutes_fake_numbers_for_pending_metrics() -> None:
    row = {
        "strategy": "Vector only",
        "answerable_questions": 24,
        "unanswerable_questions": 6,
        "hit_rate_at_5": 0.5,
        "mrr": 0.25,
        "citation_accuracy": None,
        "correct_refusal_rate": None,
        "mean_response_ms": None,
        "mean_search_ms": 12.0,
        "search_questions_measured": 24,
        "answer_requests_measured": 0,
        "citation_sentences_measured": 0,
        "refusal_requests_measured": 0,
        "generation_pending": "missing key",
    }

    table = format_markdown_table([row], "missing key")

    assert "0.500" in table
    assert "0.250" in table
    assert "Pending" in table
    assert "missing key" in table

from pathlib import Path

import pytest

from engines.final_writer import writer


@pytest.fixture
def fake_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    doc_target = tmp_path / "가나다라_통합정보구축.txt"
    doc_noise = tmp_path / "입찰업체_선정용역.txt"
    doc_target.write_text("", encoding="utf-8")
    doc_noise.write_text("", encoding="utf-8")
    monkeypatch.setattr(writer, "CORPUS_DIR", tmp_path)
    return doc_target, doc_noise


def test_user_turn_preferred_over_assistant_common_words(fake_corpus):
    doc_target, _ = fake_corpus
    history = [
        {"role": "user", "content": "가나다라 통합정보구축 알려줘"},
        {
            "role": "assistant",
            "content": "입찰 절차와 업체 자격 요건을 정리해 드립니다.",
        },
    ]
    assert writer.doc_from_history(history) == doc_target


def test_falls_back_to_assistant_when_user_has_no_project(fake_corpus):
    doc_target, _ = fake_corpus
    history = [
        {"role": "user", "content": "방금 말한 내용 요약해줘"},
        {
            "role": "assistant",
            "content": "가나다라 통합정보구축 주요 일정을 안내합니다.",
        },
    ]
    assert writer.doc_from_history(history) == doc_target


def test_explicit_source_line_still_takes_priority(fake_corpus):
    _, doc_noise = fake_corpus
    history = [
        {"role": "user", "content": "가나다라 통합정보구축 알려줘"},
        {
            "role": "assistant",
            "content": "요청하신 내용입니다.\n출처: 입찰업체_선정용역.txt",
        },
    ]
    assert writer.doc_from_history(history) == doc_noise


def test_returns_none_when_last_assistant_asked_clarification(fake_corpus):
    history = [
        {"role": "user", "content": "가나다라 통합정보구축 알려줘"},
        {
            "role": "assistant",
            "content": "어느 사업을 말씀하시는지 알려주세요.",
        },
    ]
    assert writer.doc_from_history(history) is None

from pathlib import Path

import pytest

from engines.final_writer import writer


@pytest.fixture
def fake_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    doc_a = tmp_path / "한국전자_통합정보구축.txt"
    doc_b = tmp_path / "서울시_클라우드전환.txt"
    doc_a.write_text("", encoding="utf-8")
    doc_b.write_text("", encoding="utf-8")
    monkeypatch.setattr(writer, "CORPUS_DIR", tmp_path)
    return doc_a, doc_b


@pytest.mark.parametrize(
    "msg, expected_substring",
    [
        ("안녕", "안녕하세요"),
        ("꾹하", "안녕하세요"),
        ("도움말", "이런 일을 도와드려요"),
        ("고마워요", "도움이 되었다니"),
        ("오늘 점심 뭐 먹지", "입찰 공고문 관련 질문"),
    ],
)
def test_small_talk_matches_known_categories(msg, expected_substring):
    res = writer.small_talk(msg)
    assert res is not None
    assert expected_substring in res


@pytest.mark.parametrize(
    "msg",
    [
        "",
        "한국전자 통합정보구축 사업 예산 알려줘",
        "오늘 공고 일정이 언제야?",
        "이 문장은 서른 글자가 훨씬 넘어서 스몰토크로 처리되면 안 되는 일반 질문입니다",
    ],
)
def test_small_talk_returns_none_for_bid_or_long_queries(msg):
    assert writer.small_talk(msg) is None


@pytest.mark.parametrize(
    "question, history, expected_route",
    [
        ("꾹하", [], "chat"),
        ("한국전자 제안서 작성 가이드 만들어줘", [], "guide"),
        # "가이드/초안"은 서식 단어보다 우선한다
        ("한국전자 제안서 초안 서식 포함해서 만들어줘", [], "guide"),
        ("한국전자 별지 서식 예시 보여줘", [], "form"),
        ("소요예산이 얼마인가요?", [], "budget_ask"),
        ("한국전자 통합정보구축 추진 일정 알려줘", [], "rag"),
        (
            "다른 서식도 보여줘",
            [{"role": "assistant", "content": "별지 제1호 작성 예시예요."}],
            "form",
        ),
        (
            "2번 보여줘",
            [{"role": "assistant", "content": "별지 제1호 작성 예시예요."}],
            "form",
        ),
    ],
)
def test_route_dispatches_expected_branch(
    fake_corpus, question, history, expected_route
):
    state = {"question": question, "history": history}
    assert writer.route(state) == expected_route


def test_needs_project_true_when_no_project_in_question_or_history(fake_corpus):
    state = {"question": "추진 일정이 어떻게 되나요?", "history": []}
    assert writer.needs_project(state) is True


def test_needs_project_false_when_project_in_question(fake_corpus):
    state = {"question": "한국전자 통합정보구축 추진 일정 알려줘", "history": []}
    assert writer.needs_project(state) is False


def test_needs_project_false_when_project_in_history(fake_corpus):
    state = {
        "question": "추진 일정이 어떻게 되나요?",
        "history": [
            {"role": "user", "content": "한국전자 통합정보구축 알려줘"},
            {"role": "assistant", "content": "개요를 안내해 드립니다."},
        ],
    }
    assert writer.needs_project(state) is False


def test_needs_project_false_for_whole_corpus_question(fake_corpus):
    state = {"question": "전체 공고 중에서 일정이 가장 긴 사업은?", "history": []}
    assert writer.needs_project(state) is False


def test_build_graph_compiles_with_expected_nodes():
    graph = writer.build_graph()
    nodes = set(graph.get_graph().nodes.keys())
    expected = {
        "find_doc",
        "extract",
        "fallback",
        "write",
        "build",
        "rag",
        "chat",
        "form",
        "budget_ask",
        "budget",
    }
    assert expected.issubset(nodes)


def test_answer_handles_chat_without_model_or_data():
    reply = writer.answer("꾹하")
    assert "안녕하세요" in reply


def test_guide_cache_path_and_extract_items_work():
    from engines.final_writer import guide

    items = [
        {"group": "기술", "name": "사업이해도", "score": 20, "criteria": "목표 이해"},
    ]
    cp = guide._cache_path("테스트사업", items)
    assert cp.suffix == ".json"

    sample_table = (
        "[표]\n"
        "평가부문 | 평가항목 | 평가기준 | 배점\n"
        "전략 | 사업 이해도 | 목표와 범위 이해 | 20\n"
        "전략 | 추진 전략 | 단계별 전략 타당성 | 20\n"
        "기술 | 시스템 설계 | 아키텍처 적정성 | 20\n"
        "관리 | 품질 관리 | 테스트·품질 보증 | 20\n"
        "지원 | 유지보수 | 운영 지원·교육 | 20\n"
        "합계 | | | 100\n"
        "[/표]\n"
    )
    extracted, level, _note = guide.extract_items(sample_table)
    assert level == "확정"
    assert len(extracted) == 5


def test_form_find_forms_and_router_pick_ok(tmp_path, monkeypatch):
    from engines.final_writer import form, router

    doc = tmp_path / "한국전자_통합정보구축.txt"
    doc.write_text(
        "[별지 제1호 서식] 일반현황 및 연혁\n"
        "[표]\n"
        "회사명 | | 대표자 |\n"
        "사업명 | | 전화번호 |\n"
        "[/표]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(writer, "CORPUS_DIR", tmp_path)

    forms = form.find_forms(doc.read_text(encoding="utf-8").split("\n"))
    assert len(forms) == 1
    assert forms[0]["no"] == "1"

    state = {
        "question": "일반현황",
        "history": [
            {"role": "user", "content": "한국전자 통합정보구축 서식 보여줘"},
            {"role": "assistant", "content": "어느 서식의 작성 예시를 볼까요?"},
        ],
    }
    assert router._pick_ok(state, "일반현황") is True


def test_schedule_markdown_parses_month_table():
    from engines.final_writer import schedule

    sample = (
        "사업추진 일정\n"
        "[표]\n"
        "단계 | 과업 | 세부 업무 | 추진 일정\n"
        " | | | M1 | M2 | M3\n"
        "분석 | 현황분석 | 요구사항 정의 | | | \n"
        "설계 | 아키텍처 | 화면·DB 설계 | | | \n"
        "[/표]\n"
    )
    res = schedule._schedule_markdown(sample)
    assert res is not None
    md, span, empty, title, _note = res
    assert span == "M1 ~ M3"
    assert empty is True
    assert "현황분석" in md


def test_budget_ask_lists_fake_corpus(fake_corpus):
    from engines.final_writer import budget

    out = budget.n_budget_ask({"question": "소요예산 알려줘", "history": []})
    assert "공고 2개 목록 보기" in out["answer"]
    assert "한국전자" in out["answer"]

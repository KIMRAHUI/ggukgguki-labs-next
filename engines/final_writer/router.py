"""랭그래프 라우터 · 노드 · 그래프 빌드 · answer() 진입점 모듈."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import TypedDict

from engines.final_writer.budget import (
    ASK_MARK,
    _budget_amounts,
    _budget_cands,
    _budget_doc,
    _budget_files,
    _budget_label,
    _budget_names,
    _budget_parts,
    _is_generic_budget,
    _won,
    n_budget,
    n_budget_ask,
    rank_answer,
)
from engines.final_writer.chat import (
    _BID_WORDS,
    _FILLER,
    _GREET,
    _HELP,
    _OFFTOPIC,
    _THANKS,
    HELP_TEXT,
    WHAT_TO_ASK,
    n_chat,
    small_talk,
)
from engines.final_writer.form import find_forms, form_example, pick_form
from engines.final_writer.guide import (
    build_docx,
    extract_items,
    item_ref,
    level_text,
    out_path,
    write_guides,
)
from engines.final_writer.schedule import schedule_answer
from engines.final_writer.writer import (
    FORM_WORDS,
    GENERIC,
    GUIDE_WORDS,
    ROOT,
    USE_MODEL,
    _norm,
    _tokens,
    doc_from_history,
    find_doc,
)


# =====================================================================
# 5. 랭그래프
# =====================================================================
# 그래프 입출력: answer()가 question/history 를 넣고, 그래프는 answer 를 반환한다.
#   입력 question/history 는 외부 answer(message, history)의 인자에 대응한다.
#   내부 결과: doc_path/candidates=문서 찾기, items/level/note=평가표 추출,
#   guides/model_note=작성 안내, file=생성한 docx 경로, answer=호출자에게 돌려줄 답변 문자열.
class GuideState(TypedDict, total=False):
    question: str
    history: list
    doc_path: str
    candidates: list
    items: list
    level: str
    note: str
    guides: list
    model_note: str
    file: str
    answer: str


# 질문이 작성 가이드 요청처럼 보이는지 (GUIDE_WORDS).
def is_guide_request(message: str) -> bool:
    return any(w in message for w in GUIDE_WORDS)


# 질문이 서식 예시 요청처럼 보이는지 (FORM_WORDS).
def is_form_request(message: str) -> bool:
    return any(w in message for w in FORM_WORDS)


# 대화 기록에서 마지막 assistant 답변을 가져온다 (후속 질문 판단에 사용).
def _last_assistant(history) -> str:
    for turn in reversed(history or []):
        if turn.get("role") != "user":
            return turn.get("content", "")
    return ""


# 서식 목록 직후의 말이 '서식을 고르는 말'인지 본다: 번호·호·서식 단어가 있거나, 짧고 질문 투가 아니면 선택으로 본다.
def _looks_like_pick(q: str) -> bool:
    if re.search(
        r"\d+\s*번|\d+(?:-\d+)?\s*호|다른|전부|모두|목록", q
    ) or is_form_request(q):
        return True
    return len(q.strip()) <= 20 and not re.search(
        r"\?|알려|얼마|언제|어떻|무엇|뭐|왜|누구|몇|어디|인가|니까|까요", q
    )


# ---- 소요예산 질문 및 순위: budget.py 로 분리 (기존 이름 유지) ----


def _last_user(history) -> str:
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            return turn.get("content", "")
    return ""


# 서식 목록 직후의 짧은 말("소요 예산" 등)이 실제로 목록의 서식과 맞는지 본다. 번호·호·서식 단어가 있으면 바로 서식 선택이고,
# 그런 단어 없이 짧기만 한 말은 서식 제목과 겹칠 때만 선택으로 본다 (안 맞으면 일반 질문으로 보낸다).
def _pick_ok(state, q: str) -> bool:
    if re.search(
        r"\d+\s*번|\d+(?:-\d+)?\s*호|다른|전부|모두|목록", q
    ) or is_form_request(q):
        return True
    try:
        doc = doc_from_history(state.get("history"))
        if doc is None:
            return True
        forms = find_forms(
            doc.read_text(encoding="utf-8", errors="replace").split("\n")
        )
        return pick_form(forms, q) is not None
    except Exception:
        return True


# ---- 인사·감사·도움말: chat.py 로 분리 (기존 이름 유지) ----


def route(state) -> str:
    """질문을 어느 길로 보낼지 정한다 -> "guide" | "form" | "rag".

    순서가 중요하다:
      1) 직전 답변이 서식 목록이었다면 "3번", "일반현황" 같은 짧은 대답은 서식 선택이다.
      2) 직전 답변이 서식 예시였고 "다른 서식도", "2번" 같은 말이면 서식 후속 질문이다.
      3) "가이드/초안"이 있으면 가이드 (서식 단어보다 우선: "제안서 초안"에 "서식"이 섞여도 가이드).
      4) 서식 단어가 있으면 서식.  5) 가이드 관련 단어가 있으면 가이드.  6) 그 외는 일반 질문(rag).
    """
    q = state["question"]
    if small_talk(q) is not None:  # 인사·도움말은 모델·검색 없이 바로 답한다
        return "chat"
    last = _last_assistant(state.get("history"))
    if (
        ASK_MARK in last
        and "가이드" not in q
        and "초안" not in q
        and not is_form_request(q)
        and _budget_doc(state, q) is not None
    ):  # 소요예산 공고 목록 직후에 고른 대답 (가이드·서식 요청이면 해당 흐름으로)
        return "budget"
    if (
        ASK_MARK in last
        and "가이드" not in q
        and "초안" not in q
        and not is_form_request(q)
        and len(q) <= 30
        and len(_budget_cands(q)) >= 2
    ):  # 목록 직후 이름이 여러 공고에 걸리면 그 공고들만 다시 보여 준다
        return "budget_ask"
    if (
        "작성 예시를 볼까요" in last
        and "가이드" not in q
        and "초안" not in q
        and _looks_like_pick(q)
        and _pick_ok(state, q)
    ):  # 서식 목록 직후의 대답 (예: "3번", "일반현황"). 딴 질문이면 일반 질문으로
        return "form"
    if (
        "작성 예시예요" in last
        and "가이드" not in q
        and "초안" not in q
        and re.search(r"다른|또|다음|\d+\s*번|\d+(?:-\d+)?\s*호", q)
    ):
        return "form"
    if "가이드" in q or "초안" in q:
        return "guide"
    if is_form_request(q):
        return "form"
    if is_guide_request(q):
        return "guide"
    return "budget_ask" if _is_generic_budget(q) else "rag"


# 노드: 질문으로 공고문을 찾는다. 못 찾으면 후보를 보여 주거나 사업명을 되묻는 답변을 만들고 그래프를 끝낸다.
def n_find_doc(state: GuideState):
    """입력: question. 출력: doc_path 또는 사용자에게 되물을 answer (+ candidates)."""
    q = state["question"]
    # 사업명이 없는 요청: 검색이 아무 공고나 고르지 않게, 앞 대화의 사업을 쓰고 없으면 되묻는다
    if not _tokens(q):
        p = doc_from_history(state.get("history"))
        if p is not None:
            return {"doc_path": str(p)}
        return {
            "answer": "어느 사업의 제안서 작성 가이드를 만들까요? 기관명이나 사업명을 알려 주세요."
        }
    p, cands = find_doc(q, fuzzy=True)
    if p is not None:
        return {"doc_path": str(p)}
    if cands:
        lines = "\n".join(f"- {c}" for c in cands)
        return {
            "answer": f"어느 사업의 제안서인지 정확히 모르겠어요. 아래 중에 있나요?\n{lines}\n"
            f"사업명을 조금 더 정확히 다시 입력해 주세요. 목록에 없으면 아래에서 찾아볼 수 있어요.{_project_table()}"
        }
    return {
        "answer": "어느 사업의 제안서 작성 가이드를 만들까요? 입력하신 이름과 맞는 공고를 찾지 못했어요. "
        f"기관명이나 사업명(일부도 괜찮아요)을 다시 입력해 주세요.{_project_table()}"
    }


# 노드: 공고문에서 평가표를 읽는다 (items, level, note).
def n_extract(state: GuideState):
    """입력: doc_path. 출력: 공고문에서 추출한 items, 근거 수준 level, 검산 설명 note."""
    txt = Path(state["doc_path"]).read_text(encoding="utf-8", errors="replace")
    items, level, note = extract_items(txt, Path(state["doc_path"]).name)
    return {"items": items, "level": level, "note": note}


# 노드: 평가표를 못 찾았을 때 GENERIC 공통 항목으로 대신한다 (근거 수준 "없음").
def n_fallback(state: GuideState):
    """평가표 항목이 없을 때 내부 items/level 을 기본값으로 채운다 (사용자 응답은 아직 만들지 않음)."""
    items = [
        {"group": "", "name": n, "score": None, "criteria": c, "elements": ""}
        for n, c in GENERIC
    ]
    return {"items": items, "level": "없음"}


# 노드: 항목마다 안내문을 쓴다 (모델 + 규칙 안전망).
def n_write(state: GuideState):
    """입력: doc_path/items. 출력: 항목별 guides 와 모델 또는 규칙 작성 방식 model_note."""
    project = Path(state["doc_path"]).stem
    guides, model_note = write_guides(project, state["items"], True)
    return {"guides": guides, "model_note": model_note}


# 노드: docx 를 저장하고, 화면에 보여 줄 답변 문장(근거 수준, 항목 수, 파일 경로, 주의 문구)을 만든다.
def n_build(state: GuideState):
    """입력: 문서·항목·안내문 상태. 출력: 저장된 docx 경로 file 과 최종 answer 문자열."""
    p = Path(state["doc_path"])
    project = p.stem
    out = out_path(project)
    build_docx(
        project,
        state["level"],
        state.get("note", ""),
        state["items"],
        state["guides"],
        state["model_note"],
        p.name,
        out,
    )
    label = level_text(state["level"], state["items"])[0]
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    answer = (
        f"{project} 제안서 작성 가이드 초안을 만들었어요.\n"
        f"- 근거 수준: {label}\n"
        f"- 항목 {len(state['items'])}개 (항목마다 쓰는 칸, 꼭 넣을 내용"
        + (", 예시)" if any(g.get("example") for g in state["guides"]) else ")")
        + "\n"
        f"- 파일: {rel}\n"
    )
    if any(g.get("example") for g in state["guides"]):
        answer += "※ [예시]는 이해를 돕는 가상 내용이에요. 그대로 제출하지 마세요."
    if state["level"] in ("부분", "없음", "추정"):
        answer += f"\n※ {level_text(state['level'], state['items'])[1]}"
    n_miss = sum(1 for it in state["items"] if not item_ref(it))
    if n_miss:
        answer += f"\n※ 평가기준을 찾지 못한 항목 {n_miss}개는 일반적인 안내예요. 공고문 평가표를 확인하세요."
    return {"file": str(out), "answer": answer}


# 노드: 서식 예시. 공고문은 질문 -> 대화 기록 순으로 찾고 검색은 쓰지 않는다 (엉뚱한 공고 방지).
# 못 찾으면 어느 사업인지 되묻는다.
def _seen_in_last_answer(q: str, history) -> bool:
    """질문 속 사업명 후보 단어가 모두 직전 답변(서식 목록 등)에 있는가. 있으면 목록에서 고르는 후속 말로 본다."""
    toks = _tokens(q)
    last = _norm(_last_assistant(history))
    return bool(toks) and all(t in last for t in toks)


def n_form(state: GuideState):
    """입력: question/history. 출력: 서식 예시 또는 선택 안내를 담은 answer 문자열."""
    q = state["question"]
    p, cands = find_doc(q, use_search=False, fuzzy=True)
    if p is None and cands and not _seen_in_last_answer(q, state.get("history")):
        # 새 사업명을 쓴 것 같은데(오타 포함) 못 찾았으면 앞 대화의 사업으로 넘어가지 않고 후보를 보여 준다
        lines = "\n".join(f"- {c}" for c in cands)
        return {
            "answer": f"어느 사업의 서식인지 정확히 모르겠어요. 아래 중에 있나요?\n{lines}\n"
            f"사업명을 다시 입력해 주세요. 목록에 없으면 아래에서 찾아볼 수 있어요.{_project_table()}"
        }
    if p is None:
        p = doc_from_history(state.get("history"))
    if p is None:
        if cands:
            lines = "\n".join(f"- {c}" for c in cands)
            return {
                "answer": f"어느 사업의 서식인지 정확히 모르겠어요. 아래 중에 있나요?\n{lines}\n"
                f"사업명을 다시 입력해 주세요. 목록에 없으면 아래에서 찾아볼 수 있어요.{_project_table()}"
            }
        return {
            "answer": "어느 사업의 서식 예시를 볼까요? 입력하신 이름과 맞는 공고를 찾지 못했어요. "
            f"기관명이나 사업명(일부도 괜찮아요)을 다시 입력해 주세요.{_project_table()}"
        }
    return {"doc_path": str(p), "answer": form_example(p, q)}


# 노드: 가이드·서식이 아닌 일반 질문은 팀 baseline 의 검색 답변을 그대로 쓴다.
# ---- 사업명 없이 특정 공고의 내용을 묻는 일반 질문: 검색이 아무 공고나 고르지 않게 되묻는다 ----
# 공고 하나의 세부 내용을 묻는 말 (일정, 자격, 평가 등)
_PROJECT_Q = re.compile(
    r"일정|마감|접수|기간|자격|요건|평가|배점|제출|서류|계약|과업|범위|요구|담당|문의|연락|보안|인력|하도급|예산|금액|가격|규모|발주|조건|기준|방식"
)
# 공고 전체를 묻는 말 (이런 질문은 사업명 없이도 정상이므로 되묻지 않는다)
_WHOLE_Q = re.compile(
    r"가장|전체|모든|모두|전부|각각|비교|평균|합계|몇\s*개|몇\s*곳|순위|목록|어떤\s*(?:공고|사업)|공고들|사업들"
)
ASK_PROJECT = "어느 사업에 대한 질문인지 알려 주세요. 기관명이나 사업명 일부(예: 평택시), 또는 번호(예: 3번)로 말씀해 주세요."
_PFX = ASK_PROJECT[:12]


def _project_table() -> str:
    """공고 목록 표 (번호로 고를 수 있게 되묻는 답변 끝에 붙인다)."""
    files = _budget_files()

    def cell(t: str, n: int) -> str:
        t = t.replace("|", "/").strip()
        return t if len(t) <= n else t[:n] + "…"

    rows = "\n".join(
        f"| {k} | {cell(_budget_parts(p)[0], 18)} | {cell(_budget_parts(p)[1], 42)} |"
        for k, p in enumerate(files, 1)
    )
    return (
        f"\n\n<details><summary>공고 {len(files)}개 목록 보기</summary>\n\n"
        f"| 번호 | 기관 | 사업명 |\n| --- | --- | --- |\n{rows}\n\n</details>"
    )


def _original_question(history) -> str:
    """사업을 되묻기 전에 했던 원래 질문 (되묻기가 여러 번 이어져도 처음 질문)."""
    h = list(history or [])
    i = len(h) - 1

    def is_ask(t) -> bool:
        return t.get("role") != "user" and t.get("content", "").startswith(_PFX)

    while i >= 1 and is_ask(h[i]):
        orig = h[i - 1].get("content", "")
        i -= 2
        if not (i >= 0 and is_ask(h[i])):
            return orig
    return ""


def _project_followup(state):
    """직전 답변이 사업을 되묻는 말이고 이번 말이 사업명·번호만 짧게 답한 것이면 처리한다.
    -> None(해당 없음) | {"question", "history"}(앞 질문에 사업명을 붙여 검색) | {"answer"}(다시 되묻기)"""
    q, history = state["question"], state.get("history")
    if not _last_assistant(history).startswith(_PFX):
        return None
    if len(q.strip()) > 20 or _PROJECT_Q.search(q) or _WHOLE_Q.search(q):
        return None  # 새 질문을 다시 한 것
    orig = _original_question(history)
    if not orig:
        return None
    p = _budget_doc({"history": history}, q)
    if p is not None:
        return {"question": f"{_budget_label(p)} {orig}", "history": None}
    cands = _budget_cands(q)
    if len(cands) >= 2:
        files = _budget_files()
        listing = "\n".join(f"{files.index(c) + 1}. {_budget_label(c)}" for c in cands)
        return {
            "answer": f"어느 사업에 대한 질문인지 아직 하나로 정해지지 않았어요. 아래에서 번호로 골라 주세요.\n{listing}"
        }
    return {"answer": ASK_PROJECT + _project_table()}


# ---- 사업 추진 일정 표: schedule.py 로 분리 (기존 이름 유지) ----


def needs_project(state) -> bool:
    """공고 하나의 내용을 묻는데 사업명도, 앞 대화의 사업도 없는가 (모델·검색 없이 판단)."""
    q = state["question"]
    if not _PROJECT_Q.search(q) or _WHOLE_Q.search(q):
        return False
    p, cands = find_doc(q, use_search=False)
    # 파일 이름과 겹치는 말이 있으면 사업명을 말한 것으로 본다
    if p is not None or cands:
        return False
    return doc_from_history(state.get("history")) is None


def n_rag(state: GuideState):
    """입력: question/history. baseline RAG의 답변 문자열을 그대로 answer 로 전달한다."""
    from engines.final import baseline

    ranked = rank_answer(state["question"])
    if ranked:
        return {"answer": ranked}
    fu = _project_followup(state)
    if fu:
        if "answer" in fu:
            return fu
        state = {**state, **fu}
    elif needs_project(state):
        return {"answer": ASK_PROJECT + _project_table()}

    sched = schedule_answer(
        state["question"]
    )  # 사업 일정 표는 모델 없이 공고문 표 그대로
    if sched:
        return {"answer": sched}
    ans = baseline.answer(state["question"], state.get("history"))
    if not (
        ans or ""
    ).strip():  # 서식 대화 뒤 긴 기록 때문에 모델이 빈 답을 내는 경우: 기록 없이 한 번 더
        ans = baseline.answer(state["question"], None)
    if not (ans or "").strip():
        ans = "답변을 만들지 못했어요. 질문을 조금 바꿔서 다시 물어봐 주세요."
    elif (
        re.search(r"컨텍스트.{0,20}(?:질문해|질문이 없|질문을 주)|질문이 없습니다", ans)
        and len(ans) < 120
    ):
        ans = WHAT_TO_ASK  # 모델의 "컨텍스트를 바탕으로 질문해 주세요" 같은 안내는 내부 용어라 바꾼다
    return {"answer": ans}


def build_graph():
    """랭그래프를 만든다.

    START -route-> guide: find_doc -> extract -> (항목 있음: write / 없음: fallback -> write) -> build -> END
                   form : n_form -> END
                   rag  : n_rag  -> END
    find_doc 이 공고문을 못 찾으면 되묻는 답변과 함께 바로 END.
    """
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(GuideState)
    for name, fn in [
        ("find_doc", n_find_doc),
        ("extract", n_extract),
        ("fallback", n_fallback),
        ("write", n_write),
        ("build", n_build),
        ("rag", n_rag),
        ("chat", n_chat),
        ("form", n_form),
        ("budget_ask", n_budget_ask),
        ("budget", n_budget),
    ]:
        g.add_node(name, fn)
    g.add_conditional_edges(
        START,
        route,
        {
            "guide": "find_doc",
            "form": "form",
            "rag": "rag",
            "chat": "chat",
            "budget_ask": "budget_ask",
            "budget": "budget",
        },
    )
    g.add_edge("form", END)
    g.add_conditional_edges(
        "find_doc",
        lambda s: "extract" if s.get("doc_path") else "end",
        {"extract": "extract", "end": END},
    )
    g.add_conditional_edges(
        "extract",
        lambda s: "write" if s.get("items") else "fallback",
        {"write": "write", "fallback": "fallback"},
    )
    g.add_edge("fallback", "write")
    g.add_edge("write", "build")
    g.add_edge("build", END)
    g.add_edge("rag", END)
    g.add_edge("chat", END)
    g.add_edge("budget_ask", END)
    g.add_edge("budget", END)
    return g.compile()


# 그래프는 처음 쓸 때 한 번만 만들어 재사용한다 (매 호출마다 컴파일하지 않으려고).
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def answer(message, history=None):
    """팀 화면 연결용 함수 (baseline.answer 와 같은 모양)

    입력 위치: 백엔드는 engine_fn(request.message, history)로 호출한다.
      message=이번 질문 문자열, history=이전 턴 목록([{"role": "user"|"assistant", "content": ...}, ...]).
      백엔드는 현재 질문·답변을 이 호출 뒤에 저장하므로 history 에 현재 질문은 포함되지 않는다.
    출력 위치: 반환값은 최종 답변 문자열 하나이며, backend 는 이를 ChatResponse.answer 에 넣는다.
      가이드 docx 경로와 서식 파일 경로는 별도 반환값이 아니라 답변 안의 "파일:" 줄이다.
      가이드의 "파일:" 경로는 실제 저장 위치(OUT_DIR)를 가리킨다.

    baseline.answer 와 입력·출력 규칙은 같지만, 이전 대화 사용은 같지 않다.
    writer 는 history 를 요청 분류와 이전 문서/서식 확인에 활용한다. 가이드 문장 생성에는 전달하지 않고,
    일반 질문(rag)일 때만 history 를 baseline.answer 에 전달해 RAG 답변에 반영한다.
    """
    result = get_graph().invoke({"question": message, "history": history or []})
    return result["answer"]

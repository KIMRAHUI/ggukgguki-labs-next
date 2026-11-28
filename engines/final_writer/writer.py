"""작성 도우미: 제안서 작성 가이드 초안을 .docx 로 만드는 랭그래프 에이전트.

final 엔진(#43, 루나 키메라 / 로컬 키메라)용 복사본: engines/rerank_corr/writer.py(라희님)를 복사해
연결 대상만 rerank_corr 에서 final 로 바꿨다. 안내 문장과 일반 질문은 final 엔진의 답변 모델이 쓴다.
변경점: 인사말에 팀 인사 "꾹하"(팀 이름 + 하이) 추가.

팀 화면 연결용 함수는 baseline 과 같은 모양입니다.
    answer(message, history=None) -> 답변 문자열 (파일 경로가 문장 안에 들어감)

입출력 계약 (baseline 과 비교)
    입력: message=이번 질문 문자열, history=[{"role": "user"|"assistant", "content": 문자열}, ...] 이전 대화.
    출력: 답변 문자열 하나. docx 파일 자체나 백엔드 응답 객체를 반환하지 않고, 파일이 만들어지면 경로를 답변에 적는다.
    baseline.answer 와 함수 인자·반환형은 같지만, history 사용은 다르다:
      baseline 은 이전 대화를 RAG 모델 메시지에 포함한다. writer 는 라우팅/이전 사업·서식 찾기에 쓰고,
      가이드 작성 모델에는 이전 대화를 전달하지 않는다. 일반 RAG 경로에만 history 를 baseline 으로 넘긴다.
    backend/routes/chat.py 도 엔진 함수에 (message, history) 를 넘기고 반환 문자열을 응답의 answer 로 감싼다.
    단, 현재 backend/services/engine_loader.py 는 테스트 stub 을 반환하므로 writer 와의 실제 연결은 아직 되어 있지 않다.

흐름:  START -> (작성 요청이면) find_doc -> extract -> [fallback] -> write -> build -> END
              (작성 요청이 아니면) rag -> END   (baseline.answer 그대로)

근거 수준 3단계
    확정/추정 : 공고문 평가표를 읽었고 배점 합계가 맞음(또는 90/80/70점대로 보임)
    부분      : 평가표는 읽었지만 합계가 안 맞음 -> 항목은 쓰되 배점은 확인 필요
    일반      : 평가표를 못 찾음 -> 일반 제안서 구조로 작성 (공고문 근거 아님)

원리 (왜 이렇게 만들었나)
    1) 평가표는 코드가 읽는다. 공고문(txt)의 표를 규칙 기반 파서가 읽어 평가항목·배점을 뽑는다.
       작은 로컬 모델은 숫자를 지어내기 쉬워서 표 읽기는 맡기지 않는다. 읽은 결과는 '배점 합계'로 검산하고,
       검산이 얼마나 됐는지를 근거 수준(확정/추정/부분/없음)으로 문서에 그대로 적는다.
    2) 모델은 문장만 쓴다. 항목마다 '쓰는 칸/꼭 넣을 내용/[예시]/팁/흔한 실수'를 로컬 모델(gemma4:e2b)이 JSON 으로 쓰고,
       형식을 어기거나 안내문을 베끼면 그 항목만 규칙 문장으로 바꾼다. 그래서 모델이 실패해도 초안은 항상 나온다.
    3) 양식 예시는 모델 없이 규칙으로 만든다. 공고문 별지 서식 표의 빈칸을 라벨(예: 대표자, 전화)로 채우고,
       값마다 [문서](공고문에서 가져옴) / [예시](가상 값) / [직접 작성](회사 정보 필요)을 붙인다.
       지어낸 값을 숨기지 않는 것이 합격 기준이다.
    4) 무엇을 할지는 랭그래프 route 가 고른다: 작성 가이드 / 서식 예시 / 그 외(baseline 검색 답변).

파일 구성: 1 평가표 추출 · 2 문서 찾기 · 3 모델로 안내 쓰기 · 4 docx 만들기 · 4-2 서식 예시
          5 랭그래프 · 6 @tool 과 양식 예시 루브릭 평가 · 맨 아래 CLI(질문 1회 / 대화 모드 / --rubric)

실행 확인:  uv run python -m engines.final_writer.writer "질문" [--no-model]
결과 파일은 outputs/guides/ 에 저장됩니다 (outputs 는 git 에 올라가지 않음).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import TypedDict

from engines.final import config

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / config.CORPUS
OUT_DIR = ROOT / "outputs" / "guides"

# 모델에게 줄 지시문 파일 이름 (engines/final/prompts/<이름>.txt). 바꾸면 항목별 안내문의 형식과 말투가 달라진다.
GUIDE_PROMPT = "guide_v3"
# 코드 안의 few-shot·필터 규칙이 바뀌면 올린다 (캐시 키에 들어가서 옛 캐시를 쓰지 않게 한다).
GUIDE_VERSION = "3.2"
USE_MODEL = True  # False 면 모델 없이 규칙만으로 만든 초안
PARALLEL = max(
    1, int(os.environ.get("WRITER_PARALLEL", "1"))
)  # 모델에 동시에 보낼 요청 수 (1=차례로)
_DEBUG_LOCK = __import__("threading").Lock()
MAX_MODEL_ITEMS = 25  # 항목이 이보다 많으면 앞쪽만 모델로 쓰고 나머지는 기본 문구

# 표에서 "합계 줄"로 보는 말. 공백을 없앤 칸이 이 중 하나와 똑같으면 합계 줄이다 (항목이 아니라 검산용으로만 쓴다).
TOT = ("계", "소계", "합계", "총계", "총점")
# "계량 합계", "정성평가 소계", "총 합계"처럼 앞말이 붙은 합계 줄 (앞말은 8글자까지). 항목이 아니라 합계다.
SUBTOTAL = re.compile(r"[가-힣A-Za-z0-9()·]{0,8}(?:합계|소계|총계|총점)\d?\)?")
MIN_FULL_ITEMS = 5  # 확정으로 보려면 항목이 이 개수 이상이어야 함 (표를 못 읽고 합계 100 한 줄만 읽은 경우를 확정으로 오판하지 않기 위해)
MIN_FULL_SUM = 70  # 평가표 전체로 보려면 항목 배점 합이 이 값 이상이어야 함 (정량 20점 등 일부 표를 확정으로 오판하지 않기 위해)
# 머리글에 이 말이 하나라도 있어야 평가표로 인정한다 ("배점" 열도 함께 있어야 한다).
KEY = ("항목", "평가요소", "평가기준", "평가부문", "평가내용", "평가지표", "구분")
# 배점 칸의 모양: 숫자 하나(소수 가능), 괄호나 "점" 허용. 예) 15 · (15) · 15점.
# 문장이나 "-" 는 점수가 아니므로 그 줄은 건너뛴다.
NUM = re.compile(r"^\(?(\d{1,3}(?:\.\d+)?)\)?점?$")
# 질문에 이 말이 있으면 "작성 가이드 요청"으로 본다 (route 에서 사용).
GUIDE_WORDS = (
    "작성 가이드",
    "작성가이드",
    "가이드",
    "초안",
    "제안서 작성",
    "어떻게 써",
    "어떻게 작성",
    "작성 방법",
    "작성방법",
    "작성 도우미",
    "작성도우미",
)
# 질문에 이 말이 있으면 "서식 예시 요청"으로 본다 (route 에서 사용).
FORM_WORDS = (
    "양식",
    "서식",
    "별지",
    "신청서",
    "표지",
    "위임장",
    "확약서",
    "서약서",
    "작성 예시",
    "작성예시",
    "예시 줘",
    "예시줘",
    "예시를",
    "예시 보여",
    "예시 좀",
    "참조표",
    "수용여부",
    "워드 파일",
    "워드파일",
    "워드로",
    "docx",
)
# 공고문 파일 이름을 찾을 때 버리는 흔한 말. 사업명이 아닌 단어가 점수를 올리지 않게 한다.
STOP = {
    "제안서",
    "작성",
    "가이드",
    "초안",
    "만들어",
    "만들어줘",
    "알려줘",
    "사업",
    "어떻게",
    "해줘",
    "주세요",
    "도와줘",
    "방법",
    "양식",
    "도우미",
    "대한",
    "관련",
    "위한",
    "서식",
    "별지",
    "신청서",
    "표지",
    "예시",
    "채워",
    "보여줘",
    "보여",
    "작성해줘",
    "있어",
    "있나요",
    "줘",
}

# 평가표를 못 찾았을 때 대신 쓰는 공통 항목 6개 (근거 수준 "없음", 배점 없음).  (항목 이름, 안내 문구)
GENERIC = [
    (
        "사업 이해도",
        "발주기관이 이 사업을 왜 하는지, 무엇을 이루려는지 이해하고 있음을 보여 주는 부분",
    ),
    ("추진 전략·수행 방안", "어떤 방법과 순서로 일을 진행할지 설명하는 부분"),
    ("투입 인력", "누가 참여하고 어떤 경험이 있는지 보여 주는 부분"),
    ("추진 일정", "단계별 기간과 결과물을 보여 주는 부분"),
    ("품질·보안 관리", "품질을 점검하고 정보를 지키는 방법을 설명하는 부분"),
    ("유지보수·교육", "사업이 끝난 뒤 운영 지원과 교육을 어떻게 할지 설명하는 부분"),
]


# 공백을 모두 없앤 문자열. 띄어쓰기가 제각각인 표 글자("합  계", "총 계")를 같은 것으로 비교하려고 쓴다.
def sq(s: str) -> str:
    return re.sub(r"\s+", "", s)


# =====================================================================
# 2. 문서 찾기
# =====================================================================
# 검색·비교용 정규화: 전각/반각 통일(NFKC) + 소문자.
def _norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower()


# 질문에서 두 글자 이상 단어를 뽑는다 (STOP 단어는 제외).
def _tokens(msg: str) -> list[str]:
    return [t for t in re.findall(r"[0-9a-z가-힣]{2,}", _norm(msg)) if t not in STOP]


# 점수 = 질문 단어 중 파일 이름에 들어 있는 단어들의 글자 수 합. 긴 단어가 맞을수록 점수가 크다.
def _score_name(tokens: list[str], fname: str) -> int:
    f = _norm(fname)
    return sum(len(t) for t in tokens if t in f)


# 오타가 있어도 후보를 찾는다. 질문 단어의 두 글자 조각이 공고 파일 이름에 얼마나 들어 있는지로 점수를 매긴다.
# 후보를 보여 주는 용도로만 쓰고, 이 결과로 공고를 자동 선택하지는 않는다.
_FUZZY_GENERIC = {
    "시스템",
    "구축",
    "용역",
    "고도화",
    "운영",
    "개발",
    "유지",
    "관리",
    "정보",
    "서비스",
}


def _fuzzy_cands(toks: list[str], files: list, n: int = 3) -> list[str]:
    scored = []
    for p in files:
        f = _norm(p.name)
        s = 0
        for t in toks:
            if len(t) < 3 or t in _FUZZY_GENERIC:
                continue
            bg = [t[i : i + 2] for i in range(len(t) - 1)]
            hit = sum(1 for b in bg if b in f)
            if hit / len(bg) >= 0.6:
                s += hit
        if s >= 2:
            scored.append((s, p))
    scored.sort(key=lambda x: -x[0])
    return [p.stem for s, p in scored[:n]]


def _name_overlap(toks: list[str], fname: str) -> bool:
    """질문 단어 중 하나라도 공고 파일 이름에 들어 있거나(오타 포함) 닮았는가. 단어가 없으면 True."""
    if not toks:
        return True
    f = _norm(fname)
    for t in toks:
        if t in f:
            return True
        if len(t) >= 3 and t not in _FUZZY_GENERIC:
            bg = [t[i : i + 2] for i in range(len(t) - 1)]
            if sum(1 for b in bg if b in f) / len(bg) >= 0.6:
                return True
    return False


def find_doc(message: str, use_search: bool = True, fuzzy: bool = False):
    """-> (경로 or None, 후보 이름 목록)

    원리: 사업명을 정확히 안 써도 질문으로 공고문 파일을 찾는다.
      1) 질문 단어와 파일 이름이 겹친 글자 수로 점수를 매기고, 4점 이상이면서 1등이 유일하면 그 파일.
      2) 아니면 검색(baseline.search)으로 1위 조각의 기관명·사업명을 받아 다시 파일 이름과 비교 (6점 이상, 1등 유일).
         use_search=False 이면 이 단계를 건너뛴다 (서식 요청은 엉뚱한 공고를 고르면 안 되므로 검색을 쓰지 않는다).
      3) 그래도 못 찾으면 점수가 있는 후보 이름 최대 3개를 돌려줘서 사용자에게 되묻게 한다.
    """
    files = sorted(CORPUS_DIR.glob("*.txt"))
    toks = _tokens(message)
    ranked = sorted(
        ((_score_name(toks, p.name), p) for p in files), key=lambda x: -x[0]
    )
    if (
        ranked
        and ranked[0][0] >= 4
        and (len(ranked) < 2 or ranked[0][0] > ranked[1][0])
    ):
        return ranked[0][1], []
    try:  # 이름이 정확하지 않으면 검색으로 한 번 더
        if not use_search:
            raise RuntimeError("검색 사용 안 함")
        from engines.final import baseline

        hits = baseline.search(message, 1)
        if hits:
            md = hits[0][0].metadata
            toks2 = _tokens(f"{md.get('발주 기관', '')} {md.get('사업명', '')}")
            ranked2 = sorted(
                ((_score_name(toks2, p.name), p) for p in files), key=lambda x: -x[0]
            )
            if (
                ranked2
                and ranked2[0][0] >= 6
                and (len(ranked2) < 2 or ranked2[0][0] > ranked2[1][0])
                and _name_overlap(
                    toks, ranked2[0][1].name
                )  # 질문에 공고 이름과 닮은 말이 하나도 없으면(아무말) 검색 1위를 고르지 않는다
            ):
                return ranked2[0][1], []
    except Exception:
        pass
    cands = [p.stem for s, p in ranked[:3] if s > 0]
    if (
        not cands and fuzzy
    ):  # 이름이 하나도 안 맞으면 오타일 수 있으니 비슷한 이름을 후보로 보여 준다 (가이드·서식 되묻기에서만)
        cands = _fuzzy_cands(toks, files)
    return None, cands


# =====================================================================
# 1·3·4. 평가표 추출 · 안내 작성 · docx 생성: guide.py 로 분리 (기존 이름 유지)
# =====================================================================
from engines.final_writer.guide import (
    ABSOLUTE,
    CACHE_DIR,
    FEWSHOTS,
    LEVEL_TEXT,
    PROMISE,
    VERIFIED_PATH,
    _BULLET,
    _FEWSHOT_VALUES,
    _FEWSHOT_WHERE,
    _GROUP_NUM,
    _LABEL_HINT,
    _LAST_CELL_FALLBACK,
    _LEAD,
    _NAME_END,
    _PLACEHOLDER,
    _QUANT_FINANCE,
    _QUANT_PRICE,
    _cache_path,
    _clean_example,
    _clean_must,
    _clean_text,
    _downgrade_thin_full,
    _extract_items,
    _extract_items_raw,
    _fix_group_name,
    _model_todo,
    _note_low_sum,
    _pick,
    _plain_name,
    _split_criteria,
    _verified_items,
    _verified_tables,
    _write_guides,
    build_docx,
    drop_promises,
    extract_items,
    fewshot_text,
    has_promise,
    item_ref,
    level_text,
    make_guide,
    mask_names,
    merge_rows,
    out_path,
    parse_guide,
    parse_guide_json,
    parse_guide_labels,
    parse_table,
    quant_guide,
    quant_kind,
    soften,
    table_blocks,
    template_guide,
    write_guides,
)

# =====================================================================
# 4-2. 서식(양식) 예시: form.py 로 분리 (기존 이름 유지)
# =====================================================================
from engines.final_writer.form import (
    DOC_RULES,
    EXAMPLE_ROWS,
    FAKE_LABEL_MAX,
    FAKE_RULES,
    FORM_FILE_WORDS,
    FORM_STOP,
    FORM_TITLE,
    FORM_TITLE_LOOSE,
    FORM_TITLE_ROMAN,
    GRID_ALL,
    GRID_KEEP,
    MAX_FORM_LINES,
    SKIP_MARK,
    UNIT_ONLY,
    _FORM_KIND,
    _MARK_COLOR,
    _clean_form_title,
    _clean_label,
    _example_for,
    _find_forms,
    _header_only_grids,
    _lookup,
    build_form_docx,
    fill_form,
    fill_form_base,
    find_forms,
    form_example,
    form_label,
    form_out_path,
    load_meta,
    missing_form_word,
    pick_form,
    wants_form_file,
)


def doc_from_history(history) -> Path | None:
    """앞 대화에서 마지막으로 다룬 사업 문서를 찾음

    1) 답변 속 "문서:/출처: 파일명" 줄을 최근 것부터 찾는다 (가장 정확).
    2) 없으면 사용자(role=user) 질문에서 사업명 단어로 먼저 찾고,
    3) 거기서도 못 찾았을 때만 챗봇 답변에서 찾는다 (검색은 쓰지 않는다).
    """
    la = _last_assistant(history)
    if la.startswith("어느 사업") or "<details>" in la:
        return None  # 바로 앞에서 사업을 되묻거나 후보를 보여 줬는데 사업이 정해지지 않았으면 예전 사업으로 넘어가지 않는다
    for turn in reversed(history or []):
        m = re.search(
            r"^(?:문서|출처):\s*(.+?\.txt)\s*(?:,.*)?$",
            turn.get("content", ""),
            flags=re.M,
        )
        if m and (CORPUS_DIR / m.group(1)).exists():
            return CORPUS_DIR / m.group(1)
    # 챗봇 답변 속 흔한 단어("입찰", "업체" 등)가 다른 공고 파일명과 겹쳐 엉뚱한 공고가 선택되는 것을 막기 위해
    # 사용자(role=user) 질문에서 먼저 찾고, 못 찾았을 때만 챗봇 답변에서 찾는다.
    for turn in reversed(history or []):
        if turn.get("role") != "user":
            continue
        p, _ = find_doc(turn.get("content", ""), use_search=False)
        if p is not None:
            return p
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            continue
        c = turn.get("content", "")
        # 사업을 되묻거나 후보·공고 목록을 보여 준 답변에는 여러 공고 이름이 섞여 있어서 사업을 정하는 근거로 쓰지 않는다
        if "<details>" in c or c.startswith("어느 사업"):
            continue
        p, _ = find_doc(c, use_search=False)
        if p is not None:
            return p
    return None


# =====================================================================
# 5. 랭그래프 · 라우터: router.py 로 분리 (기존 이름 유지)
# =====================================================================
from engines.final_writer.router import (
    ASK_MARK,
    ASK_PROJECT,
    GuideState,
    HELP_TEXT,
    WHAT_TO_ASK,
    _BID_WORDS,
    _FILLER,
    _GREET,
    _HELP,
    _OFFTOPIC,
    _PFX,
    _PROJECT_Q,
    _THANKS,
    _WHOLE_Q,
    _budget_amounts,
    _budget_cands,
    _budget_doc,
    _budget_files,
    _budget_label,
    _budget_names,
    _budget_parts,
    _graph,
    _is_generic_budget,
    _last_assistant,
    _last_user,
    _looks_like_pick,
    _original_question,
    _pick_ok,
    _project_followup,
    _project_table,
    _seen_in_last_answer,
    _won,
    answer,
    build_graph,
    get_graph,
    is_form_request,
    is_guide_request,
    n_budget,
    n_budget_ask,
    n_build,
    n_chat,
    n_extract,
    n_fallback,
    n_find_doc,
    n_form,
    n_rag,
    n_write,
    needs_project,
    rank_answer,
    route,
    schedule_answer,
    small_talk,
)

# =====================================================================
# 6. 에이전트 도구 (@tool) 와 양식 예시 루브릭 평가
# =====================================================================
def make_tool():
    """팀 에이전트에 끼울 도구 (langchain). 도구에는 대화 기록이 안 오므로 질문에 사업명을 넣어야 한다.

    도구 설명(docstring)이 에이전트가 이 도구를 언제 쓸지 고르는 기준이므로 할 수 있는 일과 요청 방법을 적어 둔다.
    """
    from langchain_core.tools import tool

    @tool
    def proposal_helper(request: str) -> str:
        """입찰 공고문(RFP)을 바탕으로 두 가지를 해 준다.
        (1) 제안서 작성 가이드: 평가항목별로 쓰는 칸, 꼭 넣을 내용, 예시, 팁, 흔한 실수를 담은 docx를 만든다.
        (2) 양식 예시: 공고문의 별지 서식 빈칸을 채운 작성 예시를 보여 준다 (문서 값, 가상 값, 직접 작성 칸을 구분 표시).
        request 에 사업명(또는 기관명)과 요청('작성 가이드 만들어줘', '서식 예시 줘')을 함께 적는다."""
        return answer(request)

    return proposal_helper


# 루브릭 채점용: 서식 원문에서 칸 내용 집합, 줄별 첫 라벨, 표 줄 수를 모은다.
def _form_cells(lines: list[str]) -> tuple[set, list[str], int]:
    """서식 원문의 칸 집합, 줄별 첫 라벨, 표 줄 수"""
    cells, labels, n_rows = set(), [], 0
    for raw in lines:
        t = raw.strip()
        if "|" not in t or re.fullmatch(r"[\s|:\-]*", t):
            continue
        n_rows += 1
        cs = [c.strip() for c in t.strip("|").split("|")]
        for c in cs:
            if c:
                cells.add(sq(c))
        first = next((c for c in cs if c), "")
        if first:
            labels.append(sq(first))
    return cells, labels, n_rows


# 루브릭 채점용: 서식 원문 표를 줄별 칸 목록으로 읽는다 (위치 검사에 사용).
def _form_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for raw in lines:
        t = raw.strip()
        if "|" in t and not re.fullmatch(r"[\s|:\-]*", t):
            rows.append([c.strip() for c in t.strip("|").split("|")])
    return rows


# FAKE_RULES 를 "가상 값 -> 해당 키워드 모음"으로 뒤집은 표. 위치 검사에서 그 값이 맞는 칸에 들어갔는지 확인한다.
_FAKE_KEYS = {}
for _keys, _val in FAKE_RULES:
    _FAKE_KEYS.setdefault(_val, set()).update(k.lower() for k in _keys)


def check_form_answer(doc_path: Path, form: dict, text: str) -> dict:
    """양식 예시 답변 하나를 원문과 대조해 루브릭 점수를 계산

    원리: 모델 없이 규칙으로 만든 답변이므로, 같은 규칙이 아닌 방식(원문 대조)으로 검사한다.
      - 표시없는_값: 원문에 없는 값인데 [문서]/[예시]/[직접 작성] 표시가 없는 칸 수 (합격 기준 0)
      - 문서값_오류: [문서] 표시 값이 data_list.csv 사업 정보와 다른 칸 수
      - 구조일치: 원문 표 줄 수 = 출력 줄 수 ("N줄 생략" 요약 줄의 N 을 더해서 비교)
      - 라벨_누락: 출력된 줄의 원문 첫 칸 라벨이 출력에 없는 수
      - 위치오류: [예시] 값의 왼쪽 라벨이나 머리글에 그 값의 키워드가 없는 수 (엉뚱한 칸 의심)
      - 출처_표시: "출처:"와 가상 값 경고(※)가 있는지
    한계: 표시의 유무를 같은 규칙으로 검사하므로 순환적이다. 값이 맞는 칸에 들어갔는지 등은 사람이 읽어야 안다.
    """
    lines = doc_path.read_text(encoding="utf-8", errors="replace").split("\n")
    cells, labels, n_rows = _form_cells(lines[form["start"] : form["end"]])
    meta = load_meta(doc_path)
    meta_vals = {sq(v) for v in meta.values()}
    # 출력의 • 줄만 모은다. "N줄 생략" 요약 줄은 따로 세고(omitted), 나머지 줄이 원문 몇 번째 줄에 해당하는지(orig_idx)를 기록한다.
    all_bullets = [ln[1:].strip() for ln in text.split("\n") if ln.startswith("•")]
    bullets, omitted, orig_idx = [], 0, []
    pos = 0
    for b in all_bullets:
        if SKIP_MARK in b:
            k = int(re.search(r"(\d+)" + re.escape(SKIP_MARK), b).group(1))
            omitted += k
            pos += k
            continue
        bullets.append(b)
        orig_idx.append(pos)
        pos += 1
    orows = _form_rows(lines[form["start"] : form["end"]])
    # 칸마다 검사: [예시] 위치, [문서] 값 일치, 표시 없는 값.
    unmarked, bad_doc, n_cells, misplaced = [], [], 0, []
    for bi, b in enumerate(bullets):
        orow = orows[orig_idx[bi]] if orig_idx[bi] < len(orows) else []
        hdr = next(
            (r for r in orows[: orig_idx[bi]][::-1] if sum(1 for x in r if x) >= 3), []
        )
        for ci, c in enumerate([x.strip() for x in b.split("|")]):
            if not c:
                continue
            n_cells += 1
            if (
                c.endswith("[예시]") and sq(c[:-4]) not in cells
            ):  # 칸 위치 검사: 왼쪽 라벨이나 머리글에 해당 키워드가 있어야 함
                keys = _FAKE_KEYS.get(c[:-4].strip(), set())
                near = [x for x in orow[:ci] if x] + (
                    [hdr[ci]] if ci < len(hdr) else []
                )
                if keys and not any(
                    k in sq(x).lower()
                    for x in near
                    if len(sq(x)) <= FAKE_LABEL_MAX
                    for k in keys
                ):
                    misplaced.append(c)
            if c.endswith("[문서]"):
                if sq(c[:-4]) not in meta_vals:
                    bad_doc.append(c)
            elif c.endswith("[예시]") or c.startswith("[직접 작성"):
                continue
            elif sq(c) not in cells:
                unmarked.append(c)
    out_text = sq(text)
    shown = set(orig_idx)  # 생략 표시한 반복 줄의 라벨은 누락으로 세지 않음
    row_labels = [sq(next((c for c in r if c), "")) for r in orows]
    missing = [
        lb
        for i, lb in enumerate(row_labels)
        if i in shown and lb and lb not in out_text
    ]
    return {
        "원문_표줄": n_rows,
        "출력_줄": len(bullets) + omitted,
        "구조일치": len(bullets) + omitted == n_rows,
        "위치오류": len(misplaced),
        "라벨_누락": len(missing),
        "표시없는_값": len(unmarked),
        "문서값_오류": len(bad_doc),
        "문서값수": sum(b.count("[문서]") for b in bullets),
        "예시값수": sum(b.count("[예시]") for b in bullets),
        "직접작성수": sum(b.count("[직접 작성") for b in bullets),
        "출처_표시": "출처:" in text and "※" in text,
        "_unmarked": unmarked[:3],
        "_missing": missing[:3],
        "_misplaced": misplaced[:3],
    }


def run_guide_check(n: int = 8, use_model: bool = True):
    """서로 다른 공고 n곳으로 가이드를 만들어 품질을 자동 점검한다 (파일 docx 는 만들지 않음).

    고르는 법: 평가표를 읽은 공고(확정/추정/부분)에서 무작위(seed 1118) n-1곳 + "없음" 1곳.
    점검 항목은 5-1표와 같다: 형식 안내문 복사, 문장 전체 괄호, 지어낸 숫자, [예시] 시작 문장, 사업·시스템 이름 남음,
    불릿 길이, 모델이 쓴 항목 수, 걸린 시간. 자동 점검은 눈으로 읽는 확인을 대신하지 못한다.
    결과: 터미널 표 + outputs/eval_guides_check_<시각>.csv (로컬 전용).
    """
    import csv
    import datetime
    import random

    ok, none = [], []
    for p in sorted(CORPUS_DIR.glob("*.txt")):
        items, level, _ = extract_items(
            p.read_text(encoding="utf-8", errors="replace"), p.name
        )
        (ok if items else none).append((p, items, level))
    rnd = random.Random(1118)
    picked = rnd.sample(ok, min(n - 1, len(ok))) + rnd.sample(none, min(1, len(none)))
    bad_copy = (
        "가상의 예시",
        "첫째 내용",
        "점수를 더 받는 요령",
        "자주 하는 실수 한 문장",
    )
    num_pat = re.compile(r"\d+\s*(?:단계|시간|주|개월|일|명|%|배)")
    rows, dump = [], []
    for p, items, level in picked:
        project = p.stem
        if not items:
            items = [
                {"group": "", "name": nm, "score": None, "criteria": c, "elements": ""}
                for nm, c in GENERIC
            ]
        t0 = time.time()
        guides, model_note = write_guides(project, items, use_model)
        sec = time.time() - t0
        m = re.search(r"(\d+)/(\d+)개", model_note)
        n_model = int(m.group(1)) if m else 0
        dump.append(
            f"################ {project}  (근거 {level}, 항목 {len(items)}, 모델 {n_model}, {sec:.0f}초)"
        )
        for it, g in zip(items, guides, strict=False):
            dump.append(
                f"--- {it['name']}"
                + (f" ({it['score']:g}점)" if it.get("score") is not None else "")
            )
            dump.append(f"쓰는 칸: {g.get('where', '')}")
            dump += [f"  · {b}" for b in g.get("must", [])]
            dump.append(f"[예시] {g.get('example', '')}")
            dump.append(f"팁: {g.get('tip', '')}")
            dump.append(f"흔한 실수: {g.get('mistake', '')}")
        dump.append("")
        fields = [
            (k, g.get(k, ""))
            for g in guides
            for k in ("where", "example", "tip", "mistake")
        ]
        must = [b for g in guides for b in g.get("must", [])]
        texts = [v for _, v in fields] + must
        name_toks = [
            t
            for t in re.findall(r"[가-힣A-Za-z0-9]+", project)
            if len(t) >= 5 and t.endswith(("시스템", "플랫폼", "사업"))
        ]
        if "_" in project:  # 발주기관 이름(첫 "_" 앞의 4글자 이상 낱말)도 남았는지 본다
            name_toks += re.findall(r"[가-힣A-Za-z]{4,}", project.split("_")[0])
        leak = sum(
            1
            for tx in texts
            if any(
                t in tx or (t[:3] in tx and t[-3:] in tx and len(t) > 6)
                for t in name_toks
            )
        )
        ex = [g.get("example", "") for g in guides if g.get("example")]
        rows.append(
            {
                "공고": project[:40],
                "근거수준": level,
                "항목수": len(items),
                "모델항목": n_model,
                "초": round(sec, 1),
                "예시있음": len(ex),
                "예시_우리회사시작": sum(1 for e in ex if e.startswith("우리 회사")),
                "안내문복사": sum(1 for tx in texts if any(b in tx for b in bad_copy)),
                "괄호감쌈": sum(
                    1 for _, v in fields if v.startswith("(") and v.endswith(")")
                ),
                "지어낸숫자": sum(1 for e in ex if num_pat.search(e)),
                "이름남음": leak,
                "불릿평균자": round(sum(len(b) for b in must) / max(1, len(must)), 1),
                "불릿최대자": max((len(b) for b in must), default=0),
            }
        )
        print(
            f"[{len(rows)}/{len(picked)}] {rows[-1]['공고']} {level} 항목 {len(items)} 모델 {n_model} {sec:.0f}초",
            flush=True,
        )
    keys = [
        "예시있음",
        "예시_우리회사시작",
        "안내문복사",
        "괄호감쌈",
        "지어낸숫자",
        "이름남음",
    ]
    print("\n=== 가이드 품질 점검 요약 ===")
    for r in rows:
        print(
            " | ".join(
                f"{k}={r[k]}"
                for k in ["공고", "근거수준", "항목수", "모델항목", "초"] + keys
            )
        )
    tot = {k: sum(r[k] for r in rows) for k in keys + ["항목수", "모델항목"]}
    print(
        f"합계: 항목 {tot['항목수']} · 모델이 쓴 항목 {tot['모델항목']} · 예시 {tot['예시있음']} (우리 회사로 시작 {tot['예시_우리회사시작']}) · "
        f"안내문복사 {tot['안내문복사']} · 괄호감쌈 {tot['괄호감쌈']} · 지어낸숫자 {tot['지어낸숫자']} · 이름남음 {tot['이름남음']}"
    )
    print(
        f"공고당 평균 {sum(r['초'] for r in rows) / len(rows):.0f}초, 최대 {max(r['초'] for r in rows):.0f}초"
    )
    OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    path = (
        OUT_DIR.parent
        / f"eval_guides_check_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
    )
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"저장: {path}  (로컬 전용, 외부 반출 금지)")
    txt_path = path.with_name(path.stem + "_내용.txt")
    txt_path.write_text("\n".join(dump), encoding="utf-8")
    print(
        f"저장: {txt_path}  (가이드 문장 전체, 사람이 읽어 보는 용도, 로컬 전용·외부 반출 금지)"
    )


def run_rubric(n: int = 20):
    """서로 다른 공고 n곳에서 서식을 하나씩 뽑아 양식 예시를 만들고 루브릭 점수를 낸다 (모델 안 씀)

    서식이 있는 공고를 일정 간격으로 고르고, 공고마다 서식을 번갈아 첫 서식 / 표가 가장 큰 서식으로 고른다.
    결과: 터미널 표 + outputs/eval_forms_rubric_<시각>.csv + 사람이 읽는 _답변.txt (둘 다 로컬 전용, 외부 반출 금지).
    """
    import csv
    import datetime

    docs = []
    for p in sorted(CORPUS_DIR.glob("*.txt")):
        forms = find_forms(p.read_text(encoding="utf-8", errors="replace").split("\n"))
        if forms:
            docs.append((p, forms))
    step = max(1, len(docs) // n)
    picked = docs[::step][:n]
    rows, dump = [], []
    for k, (p, forms) in enumerate(picked):
        f = (
            forms[0] if k % 2 == 0 else max(forms, key=lambda x: x["n_rows"])
        )  # 번갈아 첫 서식 / 표가 가장 큰 서식
        try:
            text = form_example(p, f"제{f['no']}호 서식 예시 줘")
            r = check_form_answer(p, f, text)
            err = ""
        except Exception as e:
            text, r, err = "", {}, f"{type(e).__name__}: {e}"
        row = {
            "번호": k + 1,
            "문서": p.stem[:28],
            "서식": f"제{f['no']}호 {f['title'][:20]}",
            "오류": err,
            **{x: y for x, y in r.items() if not x.startswith("_")},
        }
        rows.append(row)
        dump.append(
            f"=== [{k + 1}] {p.name} 제{f['no']}호 {f['title']}\n{text}\n위치 의심 예: {r.get('_misplaced')} / 표시없는 값 예: {r.get('_unmarked')} / 누락 라벨 예: {r.get('_missing')}\n"
        )
    ok = [r for r in rows if not r["오류"]]
    tot = len(rows)
    print(
        f"{'#':>2} {'문서':<30} {'서식':<26} 줄(원/출) 구조 누락 미표시 문서오류  [문서]/[예시]/[직접]"
    )
    for r in rows:
        if r["오류"]:
            print(f"{r['번호']:>2} {r['문서']:<30} 오류: {r['오류'][:50]}")
            continue
        print(
            f"{r['번호']:>2} {r['문서']:<30} {r['서식']:<26} {r['원문_표줄']:>3}/{r['출력_줄']:<3} {'O' if r['구조일치'] else 'X':^4}{r['라벨_누락']:^5}{r['표시없는_값']:^7}{r['문서값_오류']:^7} {r['문서값수']}/{r['예시값수']}/{r['직접작성수']}"
        )

    def pct(c):
        return f"{c}/{tot} ({100 * c / tot:.0f}%)" if tot else "-"

    print("\n=== 루브릭 요약 ===")
    print(
        "지어낸 값 표시(합격 기준 100%):",
        pct(sum(1 for r in ok if r["표시없는_값"] == 0)),
        "  ← 표시 없이 들어간 값 0건인 서식",
    )
    print(
        "근거 값 정확성([문서] 값이 사업 정보와 일치):",
        pct(sum(1 for r in ok if r["문서값_오류"] == 0)),
    )
    print(
        "구조 일치(원문 표 줄 수 = 출력 줄 수):",
        pct(sum(1 for r in ok if r["구조일치"])),
    )
    print("필수 라벨 누락 없음:", pct(sum(1 for r in ok if r["라벨_누락"] == 0)))
    print(
        "칸 위치 의심([예시]가 엉뚱한 칸):",
        f"{sum(r['위치오류'] for r in ok)}건 / 서식 {sum(1 for r in ok if r['위치오류'])}곳",
    )
    print("출처·가상 안내 표시:", pct(sum(1 for r in ok if r["출처_표시"])))
    print("실행 오류:", sum(1 for r in rows if r["오류"]), "건")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUT_DIR.parent / f"eval_forms_rubric_{ts}.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    txt_path = OUT_DIR.parent / f"eval_forms_rubric_{ts}_답변.txt"
    txt_path.write_text("\n".join(dump), encoding="utf-8")
    print(f"\n저장: {csv_path}\n저장: {txt_path}  (사람이 직접 확인용, 외부 반출 금지)")


# 터미널 대화 모드: 이전 질문·답변을 history 에 쌓아서 "3번", "다른 서식도" 같은 후속 질문이 이어지게 한다.
def chat():
    """터미널 대화 모드: 이전 대화를 기억하면서 이어서 물어볼 수 있음 (종료: 빈 줄 또는 q)"""
    history = []
    print("대화 모드예요. 끝내려면 q 또는 빈 줄을 입력하세요.")
    while True:
        try:
            msg = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg or msg.lower() in ("q", "quit", "exit"):
            break
        reply = answer(msg, history)
        print("\n" + reply)
        history += [
            {"role": "user", "content": msg},
            {"role": "assistant", "content": reply},
        ]


def precompute(limit: int | None = None, only: list[str] | None = None):
    """공고문 전체의 가이드를 미리 만들어 캐시에 저장한다 (이미 있으면 건너뜀). 터미널: --precompute [N] [--only 낱말 ...]"""
    files = sorted(CORPUS_DIR.glob("*.txt"))
    if only:  # 공고 이름에 낱말이 하나라도 들어 있는 것만 (작은 시험용)
        files = [f for f in files if any(o in f.stem for o in only)]
    files = files[: limit or None]
    t0 = time.time()
    for n, f in enumerate(files, 1):
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
            items, _lv, _nt = extract_items(txt, f.name)
            if not items:
                items = [
                    {
                        "group": "",
                        "name": a,
                        "score": None,
                        "criteria": b,
                        "elements": "",
                    }
                    for a, b in GENERIC
                ]
            cp = _cache_path(f.stem, items)
            if cp.exists():
                print(f"[{n}/{len(files)}] 건너뜀(이미 있음) {f.stem[:40]}", flush=True)
                continue
            t = time.time()
            _g, note = write_guides(f.stem, items, True)
            print(
                f"[{n}/{len(files)}] {time.time() - t:.0f}초 {note[:40]} | {f.stem[:40]}",
                flush=True,
            )
        except Exception as e:
            print(
                f"[{n}/{len(files)}] 실패 {type(e).__name__}: {f.stem[:40]}", flush=True
            )
    print(
        f"끝: {(time.time() - t0) / 60:.1f}분, 캐시 {len(list(CACHE_DIR.glob('*.json')))}개",
        flush=True,
    )


# 터미널 실행:  질문을 붙이면 1회 답변 / 질문 없이 실행하면 대화 모드 / --rubric N 이면 양식 예시 루브릭 평가 / --no-model 이면 모델 없이 규칙만.
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?", default=None, help="없으면 대화 모드")
    ap.add_argument(
        "--no-model", action="store_true", help="모델 없이 규칙만으로 만들기"
    )
    ap.add_argument(
        "--rubric",
        type=int,
        nargs="?",
        const=20,
        default=None,
        help="양식 예시 루브릭 평가 (공고 N곳, 기본 20)",
    )
    ap.add_argument(
        "--guides",
        type=int,
        nargs="?",
        const=8,
        default=None,
        help="여러 공고로 가이드 품질 점검 (공고 N곳, 기본 8, 모델 사용)",
    )
    ap.add_argument(
        "--precompute",
        type=int,
        nargs="?",
        const=0,
        default=None,
        help="공고문 전체(또는 앞 N개) 가이드를 미리 만들어 캐시에 저장",
    )
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="--precompute 와 함께: 이름에 이 낱말이 들어간 공고만 (시험용)",
    )
    a = ap.parse_args()
    if a.precompute is not None:
        precompute(a.precompute or None, a.only)
        raise SystemExit(0)
    if a.guides is not None:
        run_guide_check(a.guides, use_model=not a.no_model)
        raise SystemExit(0)
    if a.rubric is not None:
        run_rubric(a.rubric)
        raise SystemExit(0)
    if a.no_model:
        USE_MODEL = False
    if a.question:
        print(answer(a.question))
    else:
        chat()

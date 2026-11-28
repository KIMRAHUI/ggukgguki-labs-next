"""소요예산 되묻기·조회 및 전체 공고 금액 순위 모듈."""

from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

# ---- 소요예산 질문에 사업명이 없을 때: 공고 목록을 보여 주고 어느 사업인지 고르게 한다 ----
ASK_MARK = "어느 사업의 소요예산"
_BUDGET_RE = re.compile(
    r"소요\s*예산|사업\s*예산|예산|사업\s*비|사업\s*금액|추정\s*(?:가격|금액)"
)
_BUDGET_STOP = re.compile(
    r"알려\s*줄래|알려\s*주세요|알려\s*줘|알려|궁금해요|궁금해|궁금합니다|얼마인가요|얼마예요|얼마야|얼마|"
    r"인가요|이에요|예요|입니까|뭐예요|뭐야|무엇|말해\s*줘|보여\s*줘|해\s*줘|이번|이거|이건|공고|입찰|사업|총|"
    r"좀|그럼|그러면|은|는|이|가|을|를|도|의|에|야|요|줘"
)

_BUDGET_NAMES = None

# ---- 공고 전체를 묻는 예산 순위 질문 ("예산이 가장 많은 사업"): 공고 정보의 사업 금액으로 모델 없이 계산한다 ----
_RANK_Q = re.compile(
    r"(?:예산|금액|사업비|사업\s*금액).*(?:가장|제일|최대|최소|많|큰|높|적|작|낮|비싼|상위|하위|순위)"
    r"|(?:가장|제일|최대|최소|상위|하위).*(?:예산|금액|사업비)"
)
_AMOUNTS = None


def _is_generic_budget(q: str) -> bool:
    """예산을 묻지만 어느 사업인지 말하지 않은 짧은 질문인가 ("소요 예산", "예산이 얼마야?"). 사업명 단어가 있으면 False."""
    from engines.final_writer import writer as _w

    if not _BUDGET_RE.search(q):
        return False
    rest = _BUDGET_STOP.sub("", _BUDGET_RE.sub("", q))
    return len(re.sub(r"[^0-9a-z가-힣]", "", _w._norm(rest))) <= 1


def _budget_files() -> list:
    from engines.final_writer import writer as _w

    return sorted(_w.CORPUS_DIR.glob("*.txt"))


def _budget_names() -> dict:
    """공고 파일 이름(NFC, 확장자 뺀 것) -> (발주기관, 사업명). data_list.csv 의 전체 사업명을 쓴다 (파일 이름은 길이 제한으로 잘려 있음)."""
    global _BUDGET_NAMES
    if _BUDGET_NAMES is None:
        from engines.final_writer import writer as _w

        names = {}
        try:
            with open(
                _w.ROOT / "data" / "data_list.csv", encoding="utf-8-sig", newline=""
            ) as f:
                for row in csv.DictReader(f):
                    stem = unicodedata.normalize(
                        "NFC", Path(row.get("파일명", "")).stem
                    )
                    if stem and (row.get("사업명") or row.get("발주 기관")):
                        names[stem] = (
                            (row.get("발주 기관") or "").strip(),
                            (row.get("사업명") or "").strip(),
                        )
        except Exception:
            pass
        _BUDGET_NAMES = names
    return _BUDGET_NAMES


def _budget_parts(p: Path) -> tuple:
    stem = unicodedata.normalize("NFC", p.stem)
    org, title = _budget_names().get(stem, ("", ""))
    if not org or not title:
        o, _, t = stem.partition("_")
        org, title = org or o.strip(), title or (t or stem).strip()
    return org, title


def _budget_label(p: Path) -> str:
    org, title = _budget_parts(p)
    return f"{org} · {title}"


def _budget_doc(state, q: str):
    """공고 목록 직후의 대답에서 고른 공고 파일을 찾는다 (번호 / '이 공고' / 사업명). 못 찾으면 None."""
    from engines.final_writer import writer as _w

    files = _budget_files()
    m = re.fullmatch(
        r"\s*(\d{1,3})\s*(?:번째|번)?\s*(?:이요|이에요|요|으로|으로요|줘|주세요)?\s*", q
    )
    if m:
        n = int(m.group(1))
        return files[n - 1] if 1 <= n <= len(files) else None
    if re.search(r"이\s*공고|직전|방금|위\s*공고|이\s*사업", q):
        return _w.doc_from_history((state.get("history") or [])[:-1])
    p, _ = _w.find_doc(q, use_search=False)
    if p is not None:
        return p
    toks = _w._tokens(
        q
    )  # 목록을 보고 고르는 말이라 "평택시"처럼 짧은 이름도 받는다 (3점 이상, 1등이 유일할 때)
    ranked = sorted(
        ((_w._score_name(toks, f.name), f) for f in files), key=lambda x: -x[0]
    )
    if (
        ranked
        and ranked[0][0] >= 3
        and (len(ranked) < 2 or ranked[0][0] > ranked[1][0])
    ):
        return ranked[0][1]
    return None


def _budget_cands(q: str) -> list:
    """목록 직후에 쓴 이름과 가장 많이 겹치는 공고들 (3점 이상, 같은 점수끼리 최대 10개). 없으면 빈 목록."""
    from engines.final_writer import writer as _w

    toks = _w._tokens(q)
    ranked = sorted(
        ((_w._score_name(toks, f.name), f) for f in _budget_files()),
        key=lambda x: -x[0],
    )
    if not ranked or ranked[0][0] < 3:
        return []
    return [f for sc, f in ranked if sc == ranked[0][0]][:10]


def n_budget_ask(state):
    """소요예산 질문에 사업명이 없을 때: 공고 목록을 보여 주고 고르게 한다.
    목록 직후에 쓴 이름이 여러 공고에 걸리면(예: 평택시 2곳) 그 공고들만 원래 번호로 다시 보여 준다."""
    from engines.final_writer import writer as _w

    files = _budget_files()
    if ASK_MARK in _w._last_assistant(state.get("history")):
        cands = _budget_cands(state.get("question", ""))
        if len(cands) >= 2:
            listing = "\n".join(
                f"{files.index(p) + 1}. {_budget_label(p)}" for p in cands
            )
            return {
                "answer": f"{ASK_MARK}인지 아직 하나로 정해지지 않았어요. 아래에서 번호로 골라 주세요.\n{listing}"
            }

    def cell(t: str, n: int) -> str:
        t = t.replace("|", "/").strip()
        return t if len(t) <= n else t[:n] + "…"

    rows = "\n".join(
        f"| {k} | {cell(_budget_parts(p)[0], 18)} | {cell(_budget_parts(p)[1], 42)} |"
        for k, p in enumerate(files, 1)
    )
    return {
        "answer": (
            f"{ASK_MARK}인지 알려 주세요. 기관명이나 사업명 일부(예: 평택시), 또는 번호(예: 3번)로 말씀해 주세요.\n\n"
            f"<details><summary>공고 {len(files)}개 목록 보기</summary>\n\n"
            f"| 번호 | 기관 | 사업명 |\n| --- | --- | --- |\n{rows}\n\n</details>"
        )
    }


def n_budget(state):
    """고른 공고의 사업명을 질문 앞에 붙여 일반 질문(검색)으로 보낸다."""
    from engines.final import baseline
    from engines.final_writer import writer as _w

    p = _budget_doc(state, state["question"])
    q = f"{_budget_label(p)} {_w._last_user(state.get('history'))}"
    ans = baseline.answer(q, None)
    if not (ans or "").strip():
        ans = "답변을 만들지 못했어요. 사업명을 넣어서 다시 물어봐 주세요."
    return {"answer": ans}


def _budget_amounts() -> list:
    """[(기관, 사업명, 금액(원))] — data_list.csv 의 '사업 금액' (없거나 100만 원 미만인 공고는 뺀다)."""
    global _AMOUNTS
    if _AMOUNTS is None:
        from engines.final_writer import writer as _w

        out = []
        try:
            with open(
                _w.ROOT / "data" / "data_list.csv", encoding="utf-8-sig", newline=""
            ) as f:
                for row in csv.DictReader(f):
                    try:
                        amt = int(float(row.get("사업 금액") or 0))
                    except ValueError:
                        continue
                    if amt >= 1_000_000:  # 1원 같은 입력 오류 값은 뺀다
                        out.append(
                            (
                                (row.get("발주 기관") or "").strip(),
                                (row.get("사업명") or "").strip(),
                                amt,
                            )
                        )
        except OSError:
            pass
        _AMOUNTS = out
    return _AMOUNTS


def _won(n: int) -> str:
    return f"{n:,}원" + (f" (약 {n / 1e8:.2f}억 원)" if n >= 1e8 else "")


def rank_answer(q: str):
    """예산이 가장 많은/적은 사업 질문이면 순위 표를 돌려준다 (아니면 None)."""
    if not _RANK_Q.search(q):
        return None
    data = _budget_amounts()
    if not data:
        return None
    asc = bool(re.search(r"적|작|낮|최소|하위|저렴", q)) and not re.search(
        r"많|큰|높|최대|상위|비싼", q
    )
    m = re.search(r"(\d+)\s*(?:개|곳|건|위)", q)
    n = min(int(m.group(1)), 20) if m else 3
    ranked = sorted(data, key=lambda x: x[2], reverse=not asc)[: max(n, 1)]
    rows = "\n".join(
        f"| {k} | {o} | {t[:46]}{'…' if len(t) > 46 else ''} | {_won(a)} |"
        for k, (o, t, a) in enumerate(ranked, 1)
    )
    head = ranked[0]
    return (
        f"사업 금액이 {'가장 적은' if asc else '가장 많은'} 사업은 {head[0]}의 「{head[1]}」으로 {_won(head[2])}이에요.\n\n"
        f"| 순위 | 기관 | 사업명 | 사업 금액 |\n| --- | --- | --- |\n{rows}\n\n"
        f"공고 정보에 사업 금액이 적힌 {len(data)}개 공고 기준이에요 (금액이 비어 있거나 입력 오류인 공고는 뺐어요). 더 보려면 '상위 5개'처럼 말씀해 주세요."
    )

"""사업 추진 일정표 파싱 및 응답 모듈.

공고문의 월별 일정표(M1~M12 / 1월~12월)를 모델이 다시 쓰면 열을 빼거나 칸을 밀어 쓰므로,
코드로 원문 표를 파싱해 마크다운 표로 그대로 돌려준다.
"""

from __future__ import annotations

import os
import re
import unicodedata

_SCHED_Q = re.compile(
    r"(?:사업|추진|수행|단계|전체)\s*(?:별\s*)?일정|일정표|스케줄|마일스톤"
)
_SCHED_NOT = re.compile(r"입찰|제출|마감|접수|질의|설명회|개찰|평가|발표|계약")
_SCHED_PUA = re.compile(r"[ \t]*[\ue000-\uf8ff\U000f0000-\U000ffffd][ \t]*")
_SCHED_TABLE = re.compile(r"\[표\]\r?\n(.*?)\r?\n?\[/표\]", re.S)
_SCHED_MONTH = re.compile(r"^M\s?\d{1,2}$")
_SCHED_SPACED = re.compile(r"^[가-힣](?: [가-힣]){1,3}$")


def _schedule_markdown(text: str):
    """원문 텍스트에서 월 칸(M1~M12)이 있는 일정표를 찾아 표로 다시 만든다 -> (표, "M1 ~ M12", 월 칸이 모두 빔, 표 앞 제목 줄, 표 뒤 ※ 줄) 또는 None"""
    for m in _SCHED_TABLE.finditer(text):
        rows = [
            [c.strip() for c in ln.rstrip("\r").split("|")]
            for ln in m.group(1).split("\n")
            if ln.strip()
        ]
        mi = [
            i
            for i, r in enumerate(rows)
            if sum(bool(_SCHED_MONTH.match(c)) for c in r) >= 3
        ]
        if not mi or mi[0] == 0:
            continue
        mi = mi[0]
        months = [c for c in rows[mi] if _SCHED_MONTH.match(c)]
        head = [c for c in rows[0] if c]
        if head and re.search(r"일정|기간", head[-1]):
            head = head[:-1]  # 맨 끝의 '추진 일정'은 월 칸 묶음 이름이라 열이 아니다
        nm0 = len(months)
        # 내용 열이 정확히 3개(단계 / 과업 / 세부 업무)이고 모든 줄의 칸 수가 3 + 월 칸 수인 표만 (아니면 열이 밀릴 위험)
        if (
            len(head) != 3
            or len(rows) <= mi + 1
            or any(len(r) != 3 + nm0 for r in rows[mi + 1 :])
        ):
            continue

        def fix(c):
            return c.replace(" ", "") if _SCHED_SPACED.match(c) else c

        nm = len(months)
        body = []
        for r in rows[mi + 1 :]:
            cells = [fix(c) for c in r[:3]]
            cells += [""] * (3 - len(cells))
            body.append((cells, (r[3:] + [""] * nm)[:nm]))
        empty = not any(
            c for _, mc in body for c in mc
        )  # 색칠이 글자로 남지 않아 월 칸이 모두 빈 경우
        if empty:  # 빈 열은 보여 주지 않는다 (단계 | 과업 | 세부 업무)
            out = ["| " + " | ".join(fix(c) for c in head) + " |", "|" + " --- |" * 3]
            out += ["| " + " | ".join(cells) + " |" for cells, _ in body]
        else:
            out = [
                "| " + " | ".join([fix(c) for c in head] + months) + " |",
                "|" + " --- |" * (3 + nm),
            ]
            out += ["| " + " | ".join(cells + mc) + " |" for cells, mc in body]
        md = re.sub(r"(?m)^[ \t]+•", "•", _SCHED_PUA.sub(" • ", "\n".join(out)))
        # 표 바로 앞의 제목 줄(예: "사업추진 일정(계약 후 2025년 12월 31일까지)")과 뒤의 "※ ..." 줄도 공고문 그대로 가져온다
        before = [
            ln.strip()
            for ln in text[: m.start()].replace("\r", "").split("\n")
            if ln.strip()
        ][-1:]
        title = (
            before[0]
            if before and len(before[0]) <= 80 and re.search(r"일정|기간", before[0])
            else ""
        )
        after = text[m.end() :].replace("\r", "").lstrip("\n").split("\n", 1)[0].strip()
        note = after if after.startswith("※") and len(after) <= 120 else ""
        return md, f"{months[0]} ~ {months[-1]}", empty, title, note
    return None


_SCHED_MONTH_ANY = re.compile(r"^(?:M\s?\d{1,2}|\d{1,2}월)$")
_SCHED_MARK = re.compile(r"^[★☆●○◎■◆▲△]$")
_SCHED_SPACED_ANY = re.compile(r"^[가-힣](?: +[가-힣]){1,3}$")


def _schedule_markdown_alt(text: str):
    """월 칸이 M0.. 또는 2월.. 인 표(구분/세부 항목 + ★ 표시/비고)를 원문 그대로 표로 만든다. 셀 수가 어긋나면 None."""
    from collections import Counter

    def fix(c):
        return re.sub(r" +", "", c) if _SCHED_SPACED_ANY.match(c) else c

    for m in _SCHED_TABLE.finditer(text):
        rows = [
            [c.strip() for c in ln.rstrip("\r").split("|")]
            for ln in m.group(1).split("\n")
            if ln.strip()
        ]
        mi = [
            i
            for i, r in enumerate(rows)
            if sum(bool(_SCHED_MONTH_ANY.match(c)) for c in r) >= 3
        ]
        if not mi or mi[0] == 0:
            continue
        mi = mi[0]
        months = [c for c in rows[mi] if _SCHED_MONTH_ANY.match(c)]
        nm = len(months)
        head = [c for c in rows[0] if c]
        years = [c for c in head if re.fullmatch(r"(?:\d{4}|'\d{2})\s?년", c)]
        year = years[0] if years else ""
        nums = [int(re.sub(r"\D", "", c)) for c in months]
        wraps = sum(b <= a for a, b in zip(nums, nums[1:], strict=False))
        if wraps > (1 if len(years) >= 2 else 0) or (wraps == 1 and nums[-1] > nums[0]):
            continue  # 월 순서가 이어지지 않으면(연도 표시도 없으면) 열을 믿을 수 없다
        labels = [
            fix(c)
            for c in head
            if c not in years and c != "비고" and not re.search(r"일정|기간", c)
        ]
        body, ok = [], True
        for r in rows[mi + 1 :]:
            lead, k = [], 0
            while k < len(r) and r[k] and not _SCHED_MARK.match(r[k]):
                lead.append(r[k])
                k += 1
            if not lead:  # 앞 줄의 비고가 따로 한 줄로 나뉜 경우
                texts = [c for c in r if c]
                if (
                    "비고" not in head
                ):  # 비고 열이 없으면 월 칸 안의 글자라 어느 열인지 알 수 없다 -> 보여 주지 않는다
                    continue
                if (
                    body
                    and len(texts) == 1
                    and not _SCHED_MARK.match(texts[0])
                    and not body[-1]["note"]
                ):
                    body[-1]["note"] = texts[0]
                    continue
                if not texts:
                    continue
                ok = False
                break
            if len(lead) > 2:
                ok = False
                break
            body.append({"lead": [fix(c) for c in lead], "trail": r[k:], "note": ""})
        if not ok or len(body) < 3:
            continue
        L = Counter(len(b["trail"]) for b in body).most_common(1)[0][0]
        u = next((u for u in (1, 2) if L in (u * nm, u * nm + 1)), 0)
        relaxed = False
        if not u:
            relaxed = all(
                not any(b["trail"]) for b in body
            )  # 월 칸이 모두 비어 있으면(병합 셀 등) 칸 수는 따지지 않는다
            if not relaxed:
                continue
            u = 1
        span = u * nm
        marks_any = note_any = False
        for b in body:
            if relaxed:
                b["marks"], b["note"] = [], ""
                continue
            t = b["trail"]
            if len(t) > span + 1 or len(t) < span - 1:
                ok = False
                break
            b["marks"] = []
            for i, c in enumerate(t):
                if not c:
                    continue
                if _SCHED_MARK.match(c) and i < span and len(t) in (span, span + 1):
                    b["marks"].append(i)
                elif i == span and not _SCHED_MARK.match(c):
                    b["note"] = c
                else:
                    ok = False
            if not ok:
                break
            marks_any |= bool(b["marks"])
            note_any |= bool(b["note"])
        if not ok:
            continue
        depth = max(len(b["lead"]) for b in body)
        cols = (
            labels[:2]
            if depth == 2 and len(labels) >= 2
            else ["구분", labels[0] if labels else "세부 내용"]
            if depth == 2
            else [labels[0] if labels else "구분"]
        )
        if marks_any:
            cols.append("★ 시점")
        if note_any:
            cols.append("비고")
        out = ["| " + " | ".join(cols) + " |", "|" + " --- |" * len(cols)]
        for b in body:
            cells = (
                b["lead"]
                if len(b["lead"]) == depth
                else [""] * (depth - len(b["lead"])) + b["lead"]
            )
            if marks_any:
                cells.append(
                    " · ".join(
                        f"{months[i // u]}"
                        + ((" 초" if i % u == 0 else " 말") if u == 2 else "")
                        for i in b["marks"]
                    )
                )
            if note_any:
                cells.append(b["note"])
            out.append("| " + " | ".join(cells) + " |")
        before = [
            ln.strip()
            for ln in text[: m.start()].replace("\r", "").split("\n")
            if ln.strip()
        ][-1:]
        title = ""
        if (
            before
            and len(before[0]) <= 80
            and "[" not in before[0]
            and (
                re.search(r"일정|기간", before[0])
                or (before[0][0] in "□○" and "~" in before[0])
            )
        ):
            title = re.sub(r"^[□○]\s*", "", before[0])
        if not title:
            title = (
                f"{years[0]} {months[0]} ~ {years[-1]} {months[-1]}"
                if wraps and len(years) >= 2
                else (year + " " if year else "") + f"{months[0]} ~ {months[-1]}"
            )
        keep = []
        for ln in text[m.end() :].replace("\r", "").lstrip("\n").split("\n")[:3]:
            ln = ln.strip()
            if re.match(r"^(?:[※*]|주\s*\d\)|\d\))", ln) and len(ln) <= 160:
                keep.append(ln)
            else:
                break
        note = "\n\n".join(keep)
        return "\n".join(out), f"{months[0]} ~ {months[-1]}", True, title, note
    return None


def _schedule_text(p):
    from engines.final_writer import writer as _w

    text = p.read_text(encoding="utf-8", errors="ignore")
    found = _schedule_markdown(text) or _schedule_markdown_alt(text)
    if not found:
        return None
    md, span, empty, title, doc_note = found
    note = "※ 월별 기간은 원본 공고문에서 확인해 주세요."
    head = f"{_w._budget_label(p)}의 사업 추진 일정이에요."
    if title:
        head += f"\n\n**{title}**"
    doc_note = "\n\n".join(  # 마크다운 목록 점·번호로 바뀌지 않게
        ("\\" + ln if ln.startswith("*") else re.sub(r"^(\d+)\)", r"\1\\)", ln))
        for ln in doc_note.split("\n\n")
    )
    tail = (f"{doc_note}\n\n" if doc_note else "") + note
    return f"{head}\n\n{md}\n\n{tail}"


def schedule_answer(q: str):
    """ "{사업} 사업 일정" 질문이면 공고문의 월별 일정표를 그대로 보여 준다 (아니면 None). 끄기: WRITER_SCHEDULE_TABLE=0"""
    from engines.final_writer import writer as _w

    if os.environ.get("WRITER_SCHEDULE_TABLE") == "0":
        return None
    if not _SCHED_Q.search(q) or _SCHED_NOT.search(q.replace("접수시스템", "")):
        return None
    try:
        p, cands = _w.find_doc(q, use_search=False)
        paths = [p] if p is not None else []
        if (
            not paths and 1 <= len(cands) <= 3
        ):  # 이름이 일부만 맞는 경우(예: "케빈랩", "수협") 후보 공고가 모두 표로 만들어질 때만
            for c in cands:
                f = next(
                    (
                        f
                        for f in _w.CORPUS_DIR.glob("*.txt")
                        if unicodedata.normalize("NFC", f.stem)
                        == unicodedata.normalize("NFC", c)
                    ),
                    None,
                )
                if f is None:
                    return None
                paths.append(f)
        if not paths:
            return None
        texts = [_schedule_text(x) for x in paths]
    except Exception:
        return None
    if not all(texts):
        return None
    return "\n\n---\n\n".join(texts)

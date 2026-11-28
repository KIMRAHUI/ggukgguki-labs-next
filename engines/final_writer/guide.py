"""제안서 작성 가이드 생성 모듈 (평가표 추출 · 모델 안내 작성 · docx 생성)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
import unicodedata
from pathlib import Path

from engines.final import config
from engines.final_writer.writer import (
    GENERIC,
    GUIDE_PROMPT,
    GUIDE_VERSION,
    KEY,
    MAX_MODEL_ITEMS,
    MIN_FULL_ITEMS,
    MIN_FULL_SUM,
    NUM,
    OUT_DIR,
    PARALLEL,
    ROOT,
    SUBTOTAL,
    TOT,
    USE_MODEL,
    _DEBUG_LOCK,
    sq,
)


# =====================================================================
# 1. 도구: 평가표 추출
# =====================================================================
def table_blocks(txt: str) -> list[str]:
    """[표] 블록 + 줄 앞에 |가 붙은 마크다운 표 (빈 줄·구분선으로 잘린 조각은 이어 붙임)

    원리: 공고문 txt 에는 표가 두 가지 모양으로 들어 있다.
      (1) [표] ... [/표] 로 감싼 블록   (2) 줄이 | 로 시작하는 마크다운 표
    둘 다 "한 줄 = 칸을 | 로 나눈 문자열"인 블록 문자열로 맞춰서 돌려준다 (parse_table 이 같은 방식으로 읽도록).
    """
    # (1) [표] 블록은 정규식으로 그대로 가져온다.
    blocks = re.findall(r"\[표\]\n(.*?)\n\[/표\]", txt, flags=re.S)
    # (2) 마크다운 표: | 로 시작하는 연속된 줄을 run 에 쌓는다.
    run: list[str] = []

    # 쌓인 줄이 3줄 이상이면 하나의 표로 인정한다 (머리글 + 내용 최소 2줄). 짧은 조각은 표가 아님.
    def flush():
        if len(run) >= 3:
            blocks.append("\n".join(run))

    # 한 줄씩 보면서 표 줄이면 쌓고, 표가 아닌 줄을 만나면 쌓인 것을 마무리한다.
    # 구분선(|---|)은 내용이 없으므로 건너뛴다.
    # (표가 빈 줄로 끊긴 경우: 빈 줄은 마무리하지 않고 이어 붙여 병합 표가 두 조각이 되는 것을 막는다)
    for line in txt.split("\n"):
        if line.startswith("|"):
            s = line.strip().strip("|")
            if re.fullmatch(r"[\s|:\-]*", s):
                continue
            run.append(s)
        elif line.strip():
            flush()
            run.clear()
    flush()
    return blocks


# 머리글(head)에서 keys 중 하나가 들어 있는 열 번호를 돌려준다 (skip 에 있는 열은 제외, keys 앞쪽이 우선).
def _pick(head, keys, skip=()):
    for k in keys:
        for i, h in enumerate(head):
            if i not in skip and k in h:
                return i
    return None


# 병합 셀 표용 2차 읽기 스위치. 처음부터 켜면 잘 읽던 공고까지 달라지므로(98건 비교에서 확인),
# extract_items 가 "부분/없음"으로 끝났을 때만 켜서 다시 읽고, 더 나아졌을 때만 그 결과를 쓴다.
_LAST_CELL_FALLBACK = False


def parse_table(block: str):
    """한 표 -> (후보 목록, 표에 적힌 합계) 또는 None. 후보 = [(이름, 항목 리스트)]

    원리: 머리글 줄에서 열의 역할을 찾고(배점 열, 항목 이름 열, 대분류 열, 평가기준 열, 평가요소 열),
    본문을 한 줄씩 읽어 항목(이름·배점·기준)으로 만든다.
    공고문 표는 병합 셀 때문에 줄마다 칸 수가 달라서 다음 보정을 한다.
      - 줄이 머리글보다 짧으면(병합) 오른쪽 기준으로 열을 당겨 읽는다 (off 보정)
      - 대분류/항목 이름 칸이 비어 있으면 윗줄 값을 이어 쓴다
      - "합계/계/소계" 줄은 항목이 아니라 표의 합계(total)로 따로 저장한다
    소계가 섞인 표 때문에 합이 두 번 계산되는 경우를 대비해 후보를 3가지로 돌려준다
    (전체 / 소계 제외 / 칸이 다 찬 행만). extract_items 가 합계가 맞는 후보를 고른다.
    """
    lines = [ln for ln in block.split("\n") if ln.strip()]
    # 표 위에 '|' 없는 안내 문장(예: 고시 이름)이 붙은 표가 있어서, 앞쪽 3줄 안에서 '|'와 "배점"이 함께 있는 첫 줄부터 표로 본다.
    for k in range(min(3, len(lines))):
        if "|" in lines[k] and "배점" in lines[k]:
            lines = lines[k:]
            break
    if not lines or "|" not in lines[0]:
        return None
    # 첫 줄을 머리글로 보고, 공백을 없앤 칸 이름 목록을 만든다.
    head = [sq(c) for c in lines[0].split("|")]
    n = len(head)
    # 배점 열 = 머리글에 "배점"이 들어간 열 (여러 개면 맨 오른쪽 것을 점수로 쓴다).
    # 배점 열이 없거나 평가표 머리글 단어(KEY)가 하나도 없으면 평가표가 아니므로 버린다.
    cols = [i for i, h in enumerate(head) if "배점" in h]
    if not cols or not any(k in "".join(head) for k in KEY):
        return None
    sc = cols[-1]
    skip = set(cols)
    # 항목 이름 열 찾기:
    #   "세부평가항목"이 있으면 그것이 항목 이름이고, "평가항목/평가부문"은 대분류(group).
    #   없으면 "평가항목/항목/평가요소/구분"을 항목 이름으로 보고 대분류는 따로 찾는다.
    sub = _pick(head, ("세부평가항목", "세부항목"), skip)
    if sub is not None:
        name = sub
        group = _pick(head, ("평가부문", "평가항목", "평가분야", "구분"), skip | {name})
    else:
        name = _pick(head, ("평가항목", "항목", "평가요소", "구분"), skip)
        group = _pick(
            head,
            ("평가부문", "평가분야", "대분류", "구분"),
            skip | ({name} if name is not None else set()),
        )
        if name is None:
            name, group = group, None
    if name is None:
        return None
    # 이미 쓴 열(배점·이름·대분류)을 빼고 나머지에서 평가기준(공고문 설명 문장)과 평가요소 열을 찾는다.
    used = skip | {name} | ({group} if group is not None else set())
    crit = _pick(
        head, ("평가기준", "평가내용", "세부기준", "평가지표", "평가방법"), used
    )
    used2 = used | ({crit} if crit is not None else set())
    elem = _pick(head, ("평가요소",), used2)

    # 본문 읽기 준비: rows=항목 행 목록, total=표에 적힌 합계,
    # cur_group/cur_name=병합 셀로 비어 있는 칸에 이어 쓸 윗줄의 값.
    rows, total = [], None
    cur_group, cur_name = "", ""
    for line in lines[1:]:
        cells = [c.strip() for c in line.split("|")]
        # off = 머리글 칸 수 - 이 줄의 칸 수. 병합 셀이 있으면 줄이 머리글보다 짧아져 열 위치가 어긋나므로 off 로 보정한다.
        off = n - len(cells)

        # 열 번호 i 의 칸 값을 돌려준다.
        #   줄이 머리글보다 짧음(off>0): 오른쪽 기준으로 당겨서 읽는다 (왼쪽 칸이 병합돼 사라졌다고 보기 때문).
        #   같거나 긺(off<=0): 이름은 왼쪽 기준, 점수는 오른쪽 기준 (오른쪽 끝에 점수가 있는 표가 많다).
        def cell(i, right=False, off=off, cells=cells):
            if i is None:
                return None
            # 헤더보다 칸이 많거나 같음(off<=0): 이름은 왼쪽 기준, 점수는 오른쪽 기준.
            # 병합 셀로 칸이 줄어듦(off>0): 오른쪽 기준.
            j = i - off if (right or off > 0) else i
            return cells[j] if 0 <= j < len(cells) else None

        # 점수 칸이 없거나 숫자 모양이 아니면 항목 행이 아니므로 건너뛴다 (설명 줄, 빈 줄 등).
        s = cell(sc, right=True)
        m = NUM.match(sq(s)) if s is not None else None
        if not m and _LAST_CELL_FALLBACK and len(cells) >= 2:
            # (2차 시도에서만) 병합 셀 표에서는 "비고"가 비거나 없어서 점수가 맨 끝 칸에 오는 줄이 많다.
            # 원래 자리가 숫자가 아니면, 맨 끝 칸이 숫자일 때 그것을 점수로 읽는다 (예: "다) 제안 내용의 일치성 | 1").
            m = NUM.match(sq(cells[-1]))
        if not m:
            continue
        v = float(m.group(1))
        # 줄에 "합계/계/소계/총계/총점" 칸이 있으면 항목이 아니라 표의 합계다.
        # total 에 저장하고 항목에서는 뺀다. (벤처기업협회에서 합계를 항목으로 세어 200점이 된 실수의 재발 방지)
        if any(sq(c) in TOT for c in cells):
            total = v
            continue
        # 앞말이 붙은 합계 줄("계량 합계 | 10")도 항목이 아니다. "총"이 붙은 것은 전체 합계로 저장하고 나머지는 건너뛴다.
        sub_labels = [sq(c) for c in cells if SUBTOTAL.fullmatch(sq(c))]
        if sub_labels:
            if any("총" in x for x in sub_labels):
                total = v
            continue
        # 대분류(평가부문) 칸이 비어 있으면 윗줄 값을 계속 쓴다 (병합 셀은 첫 줄에만 값이 있다).
        g = cell(group)
        if g and g.strip():
            cur_group = g.strip()
        # 항목 이름이 비어 있으면 윗줄 항목에 이어지는 행이다 (cont=True).
        # 나중에 merge_rows 가 윗줄 항목에 배점을 더해 하나로 합친다.
        nm = (cell(name) or "").strip()
        cont = False
        if nm:
            cur_name = nm
        elif rows and cur_name:
            nm, cont = (
                cur_name,
                True,
            )  # 이름 칸이 병합되어 비어 있음 -> 윗줄 항목의 이어지는 행
        else:
            nm = cur_group or "(이름 없음)"
            cur_name = nm
        rows.append(
            {
                "group": cur_group,
                "name": nm,
                "score": v,
                "cont": cont,
                "criteria": (cell(crit) or "").strip(),
                "elements": (cell(elem) or "").strip(),
                "full": len(cells) == n,
            }
        )

    # "소계 제외" 후보 만들기: 앞선 항목 2개 이상의 합과 같은 배점이 나오면 그 줄은 소계로 보고 뺀다
    # (계층 표에서 소계가 항목처럼 한 번 더 더해지는 것을 막는다).
    nosub, run, cnt = [], 0.0, 0
    for r in rows:
        if cnt >= 2 and abs(r["score"] - run) < 0.01:
            run, cnt = 0.0, 0
            continue
        run += r["score"]
        cnt += 1
        nosub.append(r)
    # 후보 3가지를 돌려준다: 전체 / 소계 제외 / 칸이 다 찬 행만.
    cands = [
        ("전체", rows),
        ("소계 제외", nosub),
        ("전체 칸 행만", [r for r in rows if r["full"]]),
    ]
    return cands, total


# 이름 칸이 비어 윗줄에 이어진 행(cont)을 윗줄 항목에 합친다. 예) 한 항목이 세부 기준 3줄로 나뉜 표 -> 배점 3개를 더한 항목 1개.
def merge_rows(items: list[dict]) -> list[dict]:
    """이름이 비어 윗줄에 이어진 행(cont)을 윗줄 항목에 합침 (배점은 더함)"""
    out: list[dict] = []
    for r in items:
        if r.get("cont") and out:
            prev = out[-1]
            prev["score"] += r["score"]
            for k in ("criteria", "elements"):
                if r[k] and r[k] not in prev[k]:
                    prev[k] = (prev[k] + " " + r[k]).strip()
        else:
            out.append(dict(r))
    return out


# "전략 및 방법론 (20)"처럼 평가부문(대분류) 이름이 항목 이름 자리에 들어오고, 진짜 항목 이름은 평가기준 칸에
# 짧게("사업 이해도") 들어 있는 표가 있다 (머리글 칸 수가 줄 칸 수보다 적은 4단 표). 그런 경우 이름과 대분류를 바로잡는다.
_GROUP_NUM = re.compile(r"^(.*?)\s*\(\s*\d+(?:\.\d+)?\s*\)\s*$")
_BULLET = "․·ㆍ•ㅇ○-"


def _fix_group_name(it: dict) -> dict:
    m = _GROUP_NUM.match(it.get("name") or "")
    if not m:
        return it
    crit = (it.get("criteria") or "").lstrip(" \t" + _BULLET).strip()
    # 짧은 이름 꼴("사업 이해도")만 항목 이름으로 인정한다. 문장(끝이 ~다/함/음/가, 마침표 등)이면 평가기준 설명이므로 그대로 둔다.
    if not (2 <= len(crit) <= 14) or re.search(
        r"[.?!]|(?:다|함|음|임|요|가|까)$", crit
    ):
        return it
    if sq(crit) == sq(m.group(1)) or _GROUP_NUM.match(crit):
        return it
    return {
        **it,
        "group": it.get("group") or m.group(1).strip(),
        "name": crit,
        "criteria": it.get("elements") or "",
    }


# 오프라인에서 모델로 읽고 합계 검산을 통과한 평가표 (scripts/build_verified_tables.py 로 만든다).
# 공고 파일명 -> 항목 목록. 있으면 규칙 추출보다 먼저 쓴다. 파일이 없으면 기존 규칙 추출 그대로다.
VERIFIED_PATH = Path(__file__).with_name("verified_tables.json")
_VERIFIED: dict | None = None


def _verified_tables() -> dict:
    global _VERIFIED
    if _VERIFIED is None:
        try:
            _VERIFIED = json.loads(VERIFIED_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _VERIFIED = {}
    return _VERIFIED


def _verified_items(txt: str, name: str):
    """검증된 평가표가 있으면 (items, 확정, 설명), 없으면 None. 평가기준 설명은 규칙 추출 결과에서 이름이 같은 항목의 것을 가져온다."""
    v = _verified_tables().get(name)
    if not v:
        return None
    rule_items, _lv, _why = _extract_items_raw(txt)
    by_name = {re.sub(r"\s+", "", i.get("name") or ""): i for i in rule_items}
    items = []
    for it in v["items"]:
        ref = by_name.get(re.sub(r"\s+", "", it["name"]), {})
        items.append(
            {
                "group": ref.get("group") or it.get("group") or "",
                "name": it["name"],
                "score": it["score"],
                "criteria": ref.get("criteria") or it.get("criteria") or "",
                "elements": ref.get("elements") or it.get("elements") or "",
            }
        )
    total = sum(i["score"] or 0 for i in items)
    return (
        items,
        "확정",
        f"사전에 검증된 평가표입니다. 항목 배점 합이 {total:g}점입니다.",
    )


def extract_items(txt: str, name: str = ""):
    """평가표 읽기 (이름·대분류 바로잡기 포함). 본체는 _extract_items_raw. name 은 공고 파일명(검증된 평가표 조회용)."""
    if name and (hit := _verified_items(txt, name)):
        return hit
    items, level, why = _extract_items_raw(txt)
    items = [_fix_group_name(i) for i in items]
    for i in items:  # 배점이 100을 넘는 것은 표를 잘못 읽은 값(예: 줄바꿈된 '(101)')이므로 점수를 비운다
        if i.get("score") is not None and i["score"] > 100:
            i["score"] = None
    return _downgrade_thin_full(items, level, why)


def _downgrade_thin_full(items, level, why):
    """확정인데 항목이 너무 적거나 이름 없는 항목이 있으면 '부분'으로 낮추고 확인하라고 알린다.

    근거: 한국해양조사협회(원본 17항목)가 '(이름 없음) 100점' 1개만 읽고도 합계 100 이라 확정이 됐다.
    항목이 적은 정상 평가표를 부분으로 낮추는 비용(불필요한 확인 안내)보다 틀린 확정을 그대로 두는 비용이 더 크다.
    """
    if level != "확정":
        return items, level, why
    unnamed = any(
        not (i.get("name") or "").strip() or "이름 없음" in (i.get("name") or "")
        for i in items
    )
    if len(items) >= MIN_FULL_ITEMS and not unnamed:
        return items, level, why
    why += (
        f" 읽은 항목이 {len(items)}개뿐이라 평가표 일부만 읽었을 수 있어요(공고문 평가표를 꼭 확인하세요)."
        if len(items) < MIN_FULL_ITEMS
        else " 이름을 읽지 못한 항목이 있어 평가표를 정확히 읽지 못했을 수 있어요(공고문 평가표를 꼭 확인하세요)."
    )
    return items, "부분", why


def _extract_items_raw(txt: str):
    """평가표 읽기. 1차(기본 규칙)로 읽고, 결과가 "부분"이면 병합 셀용 2차 읽기를 해 본다.

    2차 결과는 '확정'이고 항목이 5개 이상이며 1차보다 많을 때만 채택한다 (잘 읽던 공고가 나빠지지 않게 하고,
    "정성 70 / 정량 30" 처럼 합계만 맞고 너무 뭉뚱그려진 결과를 확정으로 올리지 않기 위한 장치).
    """
    global _LAST_CELL_FALLBACK
    first = _extract_items(txt)
    if first[1] != "부분":
        return _note_low_sum(first)
    _LAST_CELL_FALLBACK = True
    try:
        second = _extract_items(txt)
    finally:
        _LAST_CELL_FALLBACK = False
    if second[1] == "확정" and len(second[0]) >= 5 and len(second[0]) > len(first[0]):
        return _note_low_sum(second)
    return first


# 확정/추정인데 항목 배점 합이 90 미만이면 "정성평가 항목만 읽은" 경우가 많다 (정량·가격 평가 항목이 빠짐).
# 근거: 추정 8건 중 4건, 확정 무작위 18건 중 3건(합이 90 미만인 것은 3건 모두)이 그랬다. 판정은 바꾸지 않고 설명문에 알린다.
def _note_low_sum(res):
    items, level, why = res
    s = sum(i["score"] or 0 for i in items)
    if level in ("확정", "추정") and 0 < s < 90 and "정성평가 항목만" not in why:
        why += " 정성평가 항목만 읽었을 수 있어요(정량·가격 평가 항목은 공고문에서 확인하세요)."
    return items, level, why


def _extract_items(txt: str):
    """-> (항목 리스트, 근거 수준 '확정'|'추정'|'부분'|'없음', 검증 설명)

    원리: 평가표를 읽은 결과가 맞는지를 배점 합계로 검산하고, 검산 결과를 근거 수준으로 돌려준다.
    판정 순서 (위에서부터 처음 맞는 것):
      1) 표에 적힌 합계 = 항목 배점 합, 그리고 합이 70 이상         -> 확정
         (70 미만이면 정량평가 20점 같은 일부 표가 우연히 맞은 것일 수 있어 확정으로 보지 않는다)
      2) 항목 합이 100                                            -> 확정
      3) 나뉜 표들을 합치면 100                                    -> 확정
      4) 가장 큰 표를 골라서:
         - 다른 표에 적힌 합계와 같고 합이 70 이상, 항목 5개 이상   -> 확정
         - 이 표에 합계가 있는데 다름 (항목이 빠졌을 수 있음)       -> 부분
         - 합계 줄이 없고 합이 90/80/70, 항목 5개 이상              -> 추정
         - 그 밖                                                  -> 부분
      표를 하나도 못 찾으면 '없음' (호출 쪽에서 GENERIC 공통 항목을 쓴다).
    """
    # 평가표 후보 모으기: 문서의 모든 표를 parse_table 로 읽어서, 항목이 2개 이상 나온 표만 남긴다.
    tabs = []
    for b in table_blocks(txt):
        t = parse_table(b)
        if t and any(len(c[1]) >= 2 for c in t[0]):
            tabs.append(t)
    if not tabs:
        return [], "없음", "문서에서 배점이 있는 평가표를 찾지 못했습니다."
    # 표마다, 후보(전체/소계 제외/칸이 다 찬 행만)마다 검산한다. 처음 맞는 것을 바로 돌려준다.
    for cands, total in tabs:
        for _label, items in cands:
            if len(items) < 2:
                continue
            s = sum(i["score"] for i in items)
            if (
                total is not None and abs(s - total) < 0.01 and s >= MIN_FULL_SUM
            ):  # 정량 소계(20점)처럼 일부만 맞는 경우는 확정으로 보지 않음
                return (
                    merge_rows(items),
                    "확정",
                    f"항목 배점 합 {s:g}점이 표에 적힌 합계 {total:g}점과 같습니다.",
                )
            if abs(s - 100) < 0.01:
                return merge_rows(items), "확정", f"항목 배점 합이 {s:g}점입니다."
    # 합계가 한 표에 없고 여러 표로 나뉜 경우(예: 기술/가격 표): 모든 표의 항목을 합쳐 100점이면 확정.
    allitems = [i for cands, _ in tabs for i in cands[0][1]]
    if abs(sum(i["score"] for i in allitems) - 100) < 0.01 and len(tabs) > 1:
        return (
            merge_rows(allitems),
            "확정",
            "나뉘어 있는 표를 합치면 배점이 100점입니다.",
        )
    # 여기까지 못 맞췄으면 항목이 가장 많은 표를 대표로 골라 느슨한 기준으로 판정한다.
    cands, total = max(tabs, key=lambda t: len(t[0][0][1]))
    items = cands[0][1]
    s = sum(i["score"] for i in items)
    # totals = 문서의 다른 표들에 적힌 합계 목록 (예: 별도의 "총계" 표).
    totals = [t for _, t in tabs if t is not None]
    if (
        len(items) >= 5 and s >= MIN_FULL_SUM and any(abs(s - t) < 0.01 for t in totals)
    ):  # 다른 표(총계 표)의 합계와 같음
        return (
            merge_rows(items),
            "확정",
            f"항목 배점 합 {s:g}점이 문서에 적힌 합계 {s:g}점과 같습니다.",
        )
    if (
        total is not None
    ):  # 표에 합계가 있는데 다르면(항목 누락 가능) 추정으로 올리지 않음
        return (
            merge_rows(items),
            "부분",
            f"항목 배점 합 {s:g}점이 표에 적힌 합계 {total:g}점과 다릅니다 (빠진 항목이 있을 수 있음).",
        )
    if len(items) >= 5 and any(abs(s - w) < 0.01 for w in (90, 80, 70)):
        return (
            merge_rows(items),
            "추정",
            f"항목 배점 합이 {s:g}점입니다 (표에 합계 줄이 없어 100점 여부는 확인 필요).",
        )
    return (
        merge_rows(items),
        "부분",
        f"항목 배점 합이 {s:g}점으로, 표의 합계와 맞지 않습니다.",
    )


# =====================================================================
# 3. 모델로 항목별 안내 쓰기
# =====================================================================
# 공고문 평가기준 문장을 "- ", "·", 문장 끝 등으로 쪼개 최대 3개, 각 90자까지 짧은 불릿으로 만든다 (모델 없이 쓰는 규칙 문장용).
def _split_criteria(text: str) -> list[str]:
    parts = [
        p.strip(" -·•*\t")
        for p in re.split(r"\s-\s|[·•]|(?<=[다음함])\.\s|\n", text)
        if p.strip(" -·•*\t")
    ]
    return [p[:90] for p in parts[:3]]


# 모델을 못 쓰거나 모델 출력이 형식에 안 맞을 때 쓰는 규칙 기반 안내문. 평가기준 문장을 쪼개 "꼭 넣을 내용"으로 쓴다.
# 예시·팁·실수는 모델이 쓸 때만 생기므로 비워 둔다.
def template_guide(item: dict) -> dict:
    must = _split_criteria(item.get("criteria", "")) or _split_criteria(
        item.get("elements", "")
    )
    return {
        "where": f"'{item['name']}'에 대해 발주기관이 알고 싶어 하는 내용을 보여 주는 부분입니다.",
        "must": must
        or ["공고문의 평가기준을 확인한 뒤 해당 내용을 빠짐없이 적으세요."],
        "example": "",
        "tip": "",
        "mistake": "",
    }


# 모델이 프롬프트의 형식 안내문("(가상의 예시 문장 한두 문장)" 등)을 그대로 베낄 때 지우기 위한 패턴.
_PLACEHOLDER = re.compile(
    r"\(\s*(?:가상의 예시 문장|이 항목에서|한 줄|한 문장|이 항목이)[^)]*\)\s*"
)


# 모델 출력 정리: 안내 라벨 줄을 버리고, 베낀 안내 괄호를 지우고, 문장 전체를 감싼 괄호를 벗긴다.
def _clean_text(t: str) -> str:
    """모델이 형식 안내문을 베끼거나 문장 전체를 괄호로 감싼 경우 정리"""
    parts = [
        p.strip()
        for p in t.strip().split("\n")
        if p.strip() and not _LABEL_HINT.match(p.strip())
    ]
    t = _PLACEHOLDER.sub("", " ".join(parts)).strip()
    if t.startswith("(") and t.endswith(")") and t.count("(") == 1:
        t = t[1:-1].strip()
    return t


# [예시]는 "우리 회사는"으로 시작하는 문장만 인정한다. 설명문이나 안내문이 들어오면 비워서 "예시 없음"으로 처리 (가짜 예시를 막는 장치).
def _clean_example(t: str) -> str:
    """[예시]는 '우리 회사는'으로 시작하는 문장만 인정 (안내문·설명문은 버림)"""
    t = _clean_text(t)
    return t if "우리 회사" in t[:12] else ""


# 프롬프트의 few-shot 예(다른 주제)를 모델이 그대로 복사했는지 알아보는 표식. 복사했으면 버린다.
_FEWSHOT_WHERE = "행사 운영 계획 항목은"
# 모델이 "첫째 내용:" 같은 형식 문구를 그대로 쓴 경우 앞부분을 지운다.
_LEAD = re.compile(r"^\s*(?:첫째|둘째|셋째)\s*내용\s*[:：]?\s*")
# 프롬프트의 라벨 안내 문구가 통째로 한 줄로 남은 경우를 걸러내는 패턴.
_LABEL_HINT = re.compile(r"^(?:점수를 더 받는 요령 한 문장|자주 하는 실수 한 문장)\s*$")


# "꼭 넣을 내용" 불릿 정리: 형식 문구를 지우고, 팁/흔한 실수/쓰는 칸 라벨이 섞인 줄은 버린다.
def _clean_must(lines):
    out = []
    for m in lines:
        m = _clean_text(_LEAD.sub("", m))
        if m and not re.match(r"(?:팁|흔한 실수|쓰는 칸)\s*[:：]", m):
            out.append(m)
    return out


# [예시] 후처리: 사업·시스템 이름이 예시 문장에 그대로 들어가면 "본 시스템" 같은 일반 말로 바꾼다.
# 이유: [예시]는 어느 회사나 따라 쓸 수 있는 가상 문장이어야 하는데, 모델이 사업명(예: 벤처확인종합관리시스템)을 베껴 넣는 경우가 있다.
# 원리: 사업명 안의 낱말 중 '시스템/플랫폼/사업'으로 끝나는 5글자 이상 낱말만 이름으로 보고 바꾼다 (짧은 일반어 '기존 시스템'은 건드리지 않는다).
_NAME_END = {"시스템": "본 시스템", "플랫폼": "본 플랫폼", "사업": "본 사업"}


def mask_names(text: str, project: str) -> str:
    """예시 문장 속 사업·시스템 고유 이름을 일반 말로 바꾼다 (이름이 없으면 그대로)."""
    if not text or not project:
        return text
    # 발주기관 이름: 파일 이름은 "기관명_사업명" 꼴이라 첫 "_" 앞이 기관이다. 4글자 이상 낱말을 "발주기관"으로 바꾼다
    # (예: 국립민속박물관, 한국철도공사). 모델이 기관명을 베끼는 경우가 99개 예시 중 2개 있었다.
    if "_" in project:
        for tok in re.findall(r"[가-힣A-Za-z]{4,}", project.split("_")[0]):
            text = text.replace(tok, "발주기관")
            for pre in (
                "한국",
                "국립",
                "대한",
                "서울",
            ):  # "한국발명진흥회" → "발명진흥회" 같은 줄임말도
                if tok.startswith(pre) and len(tok) - len(pre) >= 4:
                    text = text.replace(tok[len(pre) :], "발주기관")
        text = re.sub(
            r"\((?:사|재|주|유)\)\s*발주기관", "발주기관", text
        )  # "(사)벤처기업협회" -> "발주기관"
    for tok in re.findall(r"[가-힣A-Za-z0-9]+", project):
        for end, plain in _NAME_END.items():
            if len(tok) >= 5 and tok.endswith(end):
                text = text.replace(tok, plain)
                # 모델이 이름을 줄여 쓴 경우(벤처확인종합관리시스템 -> 벤처확인시스템): 앞 3글자가 같은 낱말도 이름으로 본다.
                text = re.sub(re.escape(tok[:3]) + r"[가-힣]*" + end, plain, text)
    return text


def parse_guide_json(text: str):
    """모델 출력(JSON)을 안내문 dict 로 바꾼다. 못 읽거나 필수(where, must)가 비면 None.

    원리: 작은 모델은 라벨 형식("[예시]:" 등)을 자주 빼먹어서, 키(where/must/example/tip/mistake)가 있는 JSON 으로 받는다.
    JSON 앞뒤에 잡설이 붙어도 가장 바깥 { } 만 잘라 읽는다. few-shot 문장을 베낀 출력은 거부한다.
    """
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    where = _clean_text(str(d.get("where", "")))
    must = d.get("must")
    if isinstance(must, str):
        must = [must]
    must = _clean_must([str(x) for x in (must or [])])
    if (
        not where
        or not must
        or where.startswith(_FEWSHOT_WHERE)
        or where in _FEWSHOT_VALUES
    ):
        return None
    if re.search(r"항목 이름을 넣어|무엇을 보여 주는 부분인지", where):
        return None
    ex = _clean_example(str(d.get("example", "")))
    if ex.startswith("우리 회사는 행사 준비부터") or ex in _FEWSHOT_VALUES:
        ex = ""
    return {
        "where": where,
        "must": must[:4],
        "example": ex,
        "tip": _clean_text(str(d.get("tip", ""))),
        "mistake": _clean_text(str(d.get("mistake", ""))),
    }


# JSON 으로 읽어 보고, 안 되면 라벨 방식으로 다시 읽는다 (둘 다 안 되면 None -> 규칙 문장으로 대체).
def parse_guide(text: str):
    g = parse_guide_json(text)
    if g:
        return g
    return parse_guide_labels(text)


# 옛 라벨 방식 출력("쓰는 칸:", "꼭 넣을 내용", "[예시]", "팁:", "흔한 실수:")을 읽는 대비용 파서.
def parse_guide_labels(text: str):
    where = re.search(r"쓰는 칸\s*[:：]\s*(.+)", text)
    ex = re.search(
        r"\[예시\]\s*[:：]?\s*(.+?)(?=\n\s*(?:팁|흔한 실수)\s*[:：]|\Z)",
        text,
        flags=re.S,
    )
    tip = re.search(
        r"팁\s*[:：]\s*(.+?)(?=\n\s*흔한 실수\s*[:：]|\Z)", text, flags=re.S
    )
    mis = re.search(r"흔한 실수\s*[:：]\s*(.+)", text, flags=re.S)
    block = re.search(
        r"꼭 넣을 내용\s*[:：]?\s*\n?(.*?)(?=\[예시\]|\n\s*[-•*]?\s*(?:팁|흔한 실수)\s*[:：]|\Z)",
        text,
        flags=re.S,
    )
    must = [
        ln.strip(" -·•*\t")
        for ln in (block.group(1).split("\n") if block else [])
        if ln.strip(" -·•*\t")
    ]
    must = _clean_must(must)
    if not (where and must):
        return None
    where_txt = _clean_text(where.group(1))
    if re.search(
        r"항목 이름을 넣어|무엇을 보여 주는 부분인지|한 문장으로?$", where_txt
    ):
        where_txt = ""  # 안내문을 베낀 경우 -> 호출 쪽에서 규칙 문장으로 대체
    if not where_txt:
        return None
    return {
        "where": where_txt,
        "must": [_clean_text(m) for m in must[:4]],
        "example": _clean_example(ex.group(1) if ex else ""),
        "tip": _clean_text(tip.group(1) if tip else ""),
        "mistake": _clean_text(mis.group(1) if mis else ""),
    }


# ---- 재무·신용·가격 항목: 고정 문장 ----
# 경영상태·신용평가등급·입찰가격 같은 항목은 글솜씨가 아니라 제출 서류나 산식으로 점수가 정해진다.
# 모델에게 맡기면 "신용평가 등급을 산정하여 제출하겠습니다"처럼 어색한 조언이 나와서 고정 문장을 쓴다.
_QUANT_FINANCE = re.compile(
    r"경영\s*상태|재무|신용\s*평가|신용\s*도|재정\s*(?:상태|건전)"
)
_QUANT_PRICE = re.compile(r"입찰\s*가격|가격\s*평가|가격\s*점수")


def _plain_name(name: str, kind: str = "finance") -> str:
    """항목 이름에서 글머리·번호·끝의 (배점)을 떼어 낸다. 너무 길면(문장이면) 일반 이름으로 바꾼다."""
    n = re.sub(r"^[\s\-–·ㆍ•∘◦○ㅇ․*]+", "", name or "")
    n = re.sub(r"^(?:\d+|[가-하A-Za-z])\s*[.)]\s*", "", n)
    n = re.sub(r"\s*\(\s*(?:\d+(?:\.\d+)?\s*점?|\*|계량)\s*\)\s*$", "", n).strip()
    if not n or len(n) > 18:
        return "입찰 가격" if kind == "price" else "재무·신용"
    return n


def quant_kind(item: dict):
    """'finance'(재무·신용), 'price'(가격) 또는 None. 항목 이름만 본다."""
    name = item.get("name") or ""
    if _QUANT_PRICE.search(name):
        return "price"
    if _QUANT_FINANCE.search(name):
        return "finance"
    return None


def quant_guide(item: dict):
    kind = quant_kind(item)
    if kind is None:
        return None
    name = _plain_name(item.get("name"), kind)
    if kind == "price":
        return {
            "where": f"{name} 항목은 입찰 가격에 따라 점수가 정해지는 부분입니다.",
            "must": [
                "공고문의 가격 평가 산식과 기준을 확인합니다.",
                "가격은 공고문이 정한 서식과 방법으로 제출합니다.",
                "제안서 본문에 가격을 써도 되는지 공고문에서 확인합니다.",
            ],
            "example": "",
            "tip": "가격 점수는 산식으로 정해지니, 산식과 제출 방법을 먼저 확인하세요.",
            "mistake": "산식이나 제출 방법을 확인하지 않은 채 가격서를 내는 것입니다.",
        }
    return {
        "where": f"{name} 항목은 회사의 재무 상태나 신용 등급처럼 정해진 기준으로 점수가 정해지는 부분입니다.",
        "must": [
            "공고문이 요구하는 재무·신용 관련 증빙 서류를 확인합니다.",
            "서류의 기준일과 발급 조건이 공고문과 맞는지 확인합니다.",
            "요구된 서식과 자료를 빠짐없이 제출합니다.",
        ],
        "example": "",
        "tip": "이 항목은 글솜씨보다 서류로 점수가 정해지니, 제출 기한과 서류 형식을 먼저 확인하세요.",
        "mistake": "증빙 서류의 기준일이나 발급 조건이 달라 인정받지 못하는 것입니다.",
    }


# ---- few-shot: 항목마다 돌아가며 다른 예를 보여 줘서 문장 틀이 한 가지로 굳지 않게 한다 ----
FEWSHOTS = [
    (
        "행사 운영 계획",
        {
            "where": "행사 운영 계획 항목은 행사를 어떻게 준비하고 진행할지 보여 주는 부분입니다.",
            "must": [
                "준비 일정과 담당 인력을 설명합니다.",
                "현장에서 문제가 생겼을 때의 대응 방법을 제시합니다.",
                "행사 후 결과를 점검하는 방법을 보여 줍니다.",
            ],
            "example": "우리 회사는 행사 준비부터 마무리까지 담당자를 정해 단계별로 점검하겠습니다.",
            "tip": "누가, 언제, 무엇을 하는지 나누어 쓰면 읽기 쉽습니다.",
            "mistake": "계획은 길게 쓰면서 문제가 생겼을 때의 대응은 빠뜨리는 것입니다.",
        },
    ),
    (
        "견학 프로그램 운영",
        {
            "where": "견학 프로그램 운영 항목은 방문객이 어떤 순서로 무엇을 체험하는지 보여 주는 부분입니다.",
            "must": [
                "방문 대상과 인원에 맞춘 코스를 설명합니다.",
                "안내 인력의 역할과 배치를 보여 줍니다.",
                "안전을 위한 준비 사항을 제시합니다.",
            ],
            "example": "우리 회사의 견학 코스는 대상별로 나누어 이동 시간과 설명 시간을 함께 계획하겠습니다.",
            "tip": "코스를 시간 순서로 보여 주면 평가하는 사람이 흐름을 쉽게 따라갑니다.",
            "mistake": "안내 인력이 몇 명인지만 적고 어디에서 무엇을 하는지는 밝히지 않는 경우가 많습니다.",
        },
    ),
    (
        "전시 해설 운영",
        {
            "where": "전시 해설 운영 항목은 해설을 누가 어떤 방식으로 제공할지 보여 주는 부분입니다.",
            "must": [
                "해설 방식과 대상별 구성을 설명합니다.",
                "해설 내용을 관리하고 고치는 절차를 제시합니다.",
                "이용자 의견을 받아 반영하는 방법을 보여 줍니다.",
            ],
            "example": "우리 회사는 해설 내용을 대상별로 준비하고 이용자 의견을 받아 정기적으로 고치겠습니다.",
            "tip": "해설을 만드는 과정과 고치는 과정을 나란히 쓰면 운영 방식이 분명해 보입니다.",
            "mistake": "해설 내용 자체만 길게 소개하고 운영과 관리 방법은 비워 두는 일이 흔합니다.",
        },
    ),
    (
        "고객 응대 체계",
        {
            "where": "고객 응대 체계 항목은 문의가 들어왔을 때 어떻게 받고 해결하는지 보여 주는 부분입니다.",
            "must": [
                "문의를 받는 창구와 시간을 설명합니다.",
                "문의 종류별 처리 순서를 제시합니다.",
                "처리 결과를 확인하고 기록하는 방법을 보여 줍니다.",
            ],
            "example": "우리 회사는 문의 접수부터 처리 결과 안내까지 담당자를 정해 기록으로 남기겠습니다.",
            "tip": "문의가 들어온 뒤 해결될 때까지의 순서를 한 줄씩 나열하면 이해하기 쉽습니다.",
            "mistake": "빠르게 응대하겠다는 다짐만 있고 실제 처리 순서가 보이지 않는 것이 문제가 됩니다.",
        },
    ),
]
_FEWSHOT_VALUES = {
    v for _t, g in FEWSHOTS for k, v in g.items() if isinstance(v, str)
} | {m for _t, g in FEWSHOTS for m in g["must"]}


def fewshot_text(k: int) -> str:
    topic, g = FEWSHOTS[k % len(FEWSHOTS)]
    return (
        f'\n\n아래는 형식을 보여 주는 다른 항목("{topic}")의 예입니다. '
        "내용과 문장 틀을 베끼지 말고, 주어진 평가 항목에 맞게 새로 쓰세요.\n\n"
        + json.dumps(g, ensure_ascii=False, indent=1)
    )


# ---- 결과를 약속하는 표현 거르기 ----
# "점수를 높일 수 있습니다", "좋은 점수를 받습니다" 같은 보장 투 문장은 컨설팅 문서에 맞지 않는다. 걸리면 그 칸을 비운다(팁·실수·예시)
# 또는 그 줄을 뺀다(꼭 넣을 내용). 프롬프트로 막고도 새어 나오는 것을 코드로 한 번 더 거른다.
PROMISE = re.compile(
    r"점수(?:를|가|도)?\s*(?:더\s*)?(?:높|올|받|얻|확보|잘)|높은\s*(?:점수|등급|평가)|좋은\s*(?:점수|평가|결과)|만점|고득점|"
    r"유리(?:하|합|해)|합격|선정(?:될|에)\s*(?:수|유리)|경쟁력을?\s*높"
)


# 회사가 쓰는 [예시] 문장이 과장되지 않도록, 단정·과장 낱말을 코드에서 뺀다 (예: "모든 위험에 대비", "철저히 점검").
ABSOLUTE = re.compile(
    r"(?:모든\s+|철저(?:히|하게)\s*|철저한\s+|완벽(?:히|하게)\s*|완벽한\s+|최고의\s+|최상의\s+|확실(?:히|하게)\s*|무조건\s+)"
)


def soften(text: str) -> str:
    return re.sub(r"\s{2,}", " ", ABSOLUTE.sub("", text or "")).strip()


def has_promise(text: str) -> bool:
    return bool(PROMISE.search(text or ""))


def drop_promises(g: dict) -> dict:
    for fld in ("example", "tip", "mistake"):
        if has_promise(g.get(fld, "")):
            g[fld] = ""
    g["must"] = [m for m in g.get("must", []) if not has_promise(m)]
    g["example"] = soften(g.get("example", ""))
    g["must"] = [soften(m) for m in g["must"]]
    # 작은 모델이 '단순히 …'로 시작하는 틀을 거의 매번 쓴다. 프롬프트로 안 막히니 코드에서 앞의 '단순히 '만 뗀다.
    g["mistake"] = re.sub(r"^\s*단순히\s+", "", g.get("mistake", ""))
    return g


# 모델에게 맡길 항목: 앞쪽 MAX_MODEL_ITEMS 개 중 고정 문장 항목(재무·신용·가격)을 뺀 것. (순번, 항목) 목록.
def _model_todo(items: list[dict]) -> list:
    return [
        (k, i) for k, i in enumerate(items[:MAX_MODEL_ITEMS]) if quant_kind(i) is None
    ]


# ---- 가이드 캐시 (로컬 전용: outputs/guides/_cache, 공고문 내용이 들어 있으니 깃에 올리지 않는다) ----
# 같은 공고문 + 같은 지시문 + 같은 모델이면 모델을 다시 돌리지 않고 저장해 둔 안내문을 쓴다. WRITER_NO_CACHE=1 이면 끈다.
CACHE_DIR = OUT_DIR / "_cache"


def _cache_path(project: str, items: list[dict]) -> Path:
    import hashlib

    sig = json.dumps(
        [
            [i.get("name"), i.get("score"), i.get("criteria"), i.get("elements")]
            for i in items
        ],
        ensure_ascii=False,
        sort_keys=True,
    )
    h = hashlib.sha1(
        f"{GUIDE_PROMPT}|{GUIDE_VERSION}|{config.CHAT_MODEL}|{sig}".encode()
    ).hexdigest()[:12]
    safe = re.sub(r'[\\/:*?"<>|]', "_", project)[:50]
    return CACHE_DIR / f"{safe}__{h}.json"


def write_guides(project: str, items: list[dict], use_model: bool):
    """캐시가 있으면 그것을, 없으면 모델로 만들어 캐시에 저장한다."""
    cp = (
        _cache_path(project, items)
        if (use_model and USE_MODEL and not os.environ.get("WRITER_NO_CACHE"))
        else None
    )
    if cp and cp.exists():
        try:
            d = json.loads(cp.read_text(encoding="utf-8"))
            return d["guides"], d["note"] + " (저장된 결과 사용)"
        except Exception:
            pass
    guides, note = _write_guides(project, items, use_model)
    if cp and note.startswith("로컬 모델"):
        m = re.search(r"(\d+)/", note)
        want = len(_model_todo(items))
        if m and int(m.group(1)) >= max(
            1, int(want * 0.8)
        ):  # 대부분 성공했을 때만 저장
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cp.write_text(
                json.dumps({"guides": guides, "note": note}, ensure_ascii=False),
                encoding="utf-8",
            )
    return guides, note


def _write_guides(project: str, items: list[dict], use_model: bool):
    """항목마다 안내문(dict)을 만든다 -> (안내문 목록, 작성 방식 설명 문자열).

    원리: 먼저 모든 항목을 규칙 문장(template_guide)으로 채워 두고, 모델이 쓴 결과가 형식에 맞는 항목만 덮어쓴다.
    모델 호출이 실패하거나 출력이 형식에 안 맞으면 그 항목은 규칙 문장이 남으므로 초안은 항상 완성된다.
    """
    # 1) 전부 규칙 문장으로 먼저 채운다 (안전망).
    guides = [template_guide(i) for i in items]
    for k, i in enumerate(
        items
    ):  # 재무·신용·가격 항목은 고정 문장 (모델을 쓰지 않는다)
        qg = quant_guide(i)
        if qg:
            guides[k] = qg
    n_fixed = sum(1 for i in items if quant_kind(i))
    if not (use_model and USE_MODEL):
        return guides, "모델 없이 규칙만으로 작성"
    try:
        from langchain.messages import HumanMessage, SystemMessage

        from engines.final import baseline

        model = baseline.make_chat_model()
        system = baseline.load_prompt(GUIDE_PROMPT)
    except Exception as e:  # 모델을 못 불러도 초안은 만든다
        return guides, f"모델을 쓰지 못해 규칙만으로 작성 ({type(e).__name__})"
    # 2) 항목마다 모델에게 (사업명, 평가부문, 항목, 배점, 평가기준, 평가요소)를 주고 JSON 을 받는다.
    #    항목이 많으면 앞쪽 MAX_MODEL_ITEMS 개만 모델로 쓴다 (시간 제한).
    done = 0

    def one(k, item):
        """항목 하나를 모델로 써서 (k, 안내문 dict 또는 None) 을 돌려준다."""
        crit = (item.get("criteria") or "")[:500] or "(적혀 있지 않음)"
        elem = (item.get("elements") or "")[:300]
        score = f"{item['score']:g}점" if item.get("score") is not None else "(미표기)"
        msg = (
            f"사업: {project}\n평가부문: {item.get('group') or '-'}\n평가항목: {item['name']}\n"
            f"배점: {score}\n평가기준(공고문 원문): {crit}\n평가요소: {elem or '-'}"
        )
        try:
            r = model.invoke(
                [SystemMessage(system + fewshot_text(k)), HumanMessage(msg)]
            )
            raw = getattr(r, "text", None) or r.content
            g = parse_guide(raw)
            # WRITER_DEBUG=1 이면 모델 원본 출력을 파일에 남겨서 파싱 실패 원인을 볼 수 있게 한다.
            if os.environ.get("WRITER_DEBUG"):
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                with (
                    _DEBUG_LOCK,
                    open(
                        OUT_DIR / "_raw_model_output.txt", "a", encoding="utf-8"
                    ) as fh,
                ):
                    fh.write(
                        f"=== [{k + 1}] {item['name']} (파싱 {'성공' if g else '실패'})\n{raw}\n\n"
                    )
        except Exception:
            g = None
        return k, g

    # 항목끼리는 서로 영향이 없으므로 WRITER_PARALLEL(기본 1) 개씩 동시에 요청할 수 있다.
    # 1이면 예전처럼 하나씩 차례로 쓴다. 2 이상은 Ollama 서버도 OLLAMA_NUM_PARALLEL 을 같은 값으로 켜야 실제로 빨라진다.
    todo = _model_todo(items)
    if PARALLEL > 1 and len(todo) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=PARALLEL) as ex:
            results = list(
                ex.map(lambda kv: one(*kv), todo)
            )  # map 은 입력 순서대로 결과를 돌려준다
    else:
        results = [one(k, item) for k, item in todo]
    # 파싱에 성공한 항목만 규칙 문장을 모델 문장으로 바꾼다.
    for k, g in results:
        if g:
            for fld in (
                "where",
                "example",
                "tip",
                "mistake",
            ):  # 사업·시스템·기관 이름 일반화
                g[fld] = mask_names(g.get(fld, ""), project)
            g["must"] = [mask_names(b, project) for b in g.get("must", [])]
            g = drop_promises(g)
            if not g[
                "must"
            ]:  # 보장 문장을 빼고 나니 남은 줄이 없으면 규칙 문장을 그대로 둔다
                continue
            guides[k] = g
            done += 1
    return (
        guides,
        f"로컬 모델 {config.CHAT_MODEL}로 {done}/{len(items)}개 항목의 안내 작성"
        + (f" (재무·가격 항목 {n_fixed}개는 고정 문장)" if n_fixed else ""),
    )


# =====================================================================
# 4. .docx 만들기
# =====================================================================
# 근거 수준별 문서 표시: (제목 라벨, 설명). 문서 맨 위 노란 상자와 답변 문장에 쓰인다.
# 근거가 약할수록 사용자가 공고문을 다시 확인하도록 안내한다.
LEVEL_TEXT = {
    "확정": (
        "RFP 근거",
        "공고문의 평가표를 읽어 만든 초안입니다.",
    ),
    "추정": (
        "RFP 근거 (일부 확인 필요)",
        "공고문의 평가표를 바탕으로 만든 초안입니다. 정정공고나 변경공고로 평가 항목이 바뀌었을 수 있으니, 원본의 공고문도 함께 확인하세요.",
    ),
    "부분": (
        "부분 근거",
        "공고문의 평가표를 바탕으로 만든 초안입니다. 정정공고나 변경공고로 평가 항목이 바뀌었을 수 있으니, 원본의 공고문도 함께 확인하세요.",
    ),
    "없음": (
        "일반 안내",
        "이 공고문에서 평가표를 찾지 못해 일반적인 제안서 구조로 작성했습니다. 평가 항목은 원본의 공고문과 제안서 작성 지침으로 확인하세요.",
    ),
}


# 근거 수준 라벨·설명. 평가표를 읽었는데(확정·추정·부분) 모든 항목의 평가기준 설명이 비어 있으면
# "RFP 근거"라고만 쓰면 오해하므로, 항목 이름·배점만 읽었다고 따로 알린다.
def level_text(level: str, items: list) -> tuple:
    label, desc = LEVEL_TEXT[level]
    if (
        level in ("확정", "추정", "부분")
        and items
        and all(not item_ref(it) for it in items)
    ):
        return (
            "평가표 항목만 읽음 (평가기준 설명 없음)",
            "공고문의 평가표에서 항목 이름은 읽었지만, 항목별 평가기준 설명은 찾지 못했습니다. 아래 내용은 일반적인 안내이니 공고문 원문의 평가표를 꼭 확인하세요.",
        )
    return label, desc


# 항목의 공고문 근거 문장. 머리글 낱말("평가기준" 등)만 들어 있거나 비어 있으면 근거 없음("").
def item_ref(item: dict) -> str:
    ref = (item.get("criteria") or item.get("elements") or "").strip()
    return (
        ""
        if sq(ref) in ("", "-", "평가기준", "평가요소", "평가항목", "평가내용", "배점")
        else ref
    )


def build_docx(project, level, note, items, guides, model_note, src_name, path: Path):
    """안내문을 .docx 로 저장한다.

    구성: 제목 -> 근거 수준 상자(노랑) -> 항목마다 [제목 + 항목 표(쓰는 칸/꼭 넣을 내용/[예시]/팁/흔한 실수/공고문 평가기준)]
          -> 끝에 "작성 가이드라인 안내"(내부 근거·모델 정보는 넣지 않음). 고객사에 그대로 전달할 수 있게 표 색으로 칸 종류를 구분한다.
    """
    try:
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt, RGBColor
    except ImportError as e:
        raise RuntimeError(
            "python-docx 가 필요합니다: uv pip install python-docx"
        ) from e

    # python-docx 도우미: fmt=글자 모양, shade=칸 배경색, para=문단 추가.
    FONT = "맑은 고딕"
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin = sec.bottom_margin = Cm(1.8)

    def fmt(run, size=10.5, bold=False, color=None, italic=False):
        run.font.name = FONT
        run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        run.font.size = Pt(size)
        run.bold = bold
        run.italic = italic
        if color:
            run.font.color.rgb = RGBColor.from_string(color)

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), fill)
        tcPr.append(shd)

    def para(text="", size=10.5, bold=False, color=None, after=4, italic=False):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(after)
        if text:
            fmt(p.add_run(text), size, bold, color, italic)
        return p

    para("제안서 작성 가이드 (초안)", 20, True, "1F2937", after=2)
    para(project, 11, False, "6B7280", after=8)

    label, desc = level_text(level, items)
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    shade(c, "FEF9C3")
    c.paragraphs[0].paragraph_format.space_after = Pt(2)
    fmt(c.paragraphs[0].add_run(f"근거 수준: {label}"), 10.5, True)
    p2 = c.add_paragraph()
    fmt(p2.add_run(desc), 10)
    p3 = c.add_paragraph()
    fmt(
        p3.add_run(
            "[예시] 표시는 이해를 돕기 위한 가상 내용입니다. 그대로 제출하지 말고 우리 회사 내용으로 바꿔 쓰세요."
        ),
        10,
        False,
        "92400E",
    )
    para("", after=4)

    # 항목마다: 제목(번호·이름·배점) -> 평가부문 -> 2열 표 (왼쪽 라벨, 오른쪽 내용).
    # 비어 있는 예시·팁·실수 행은 만들지 않는다.
    for k, (item, g) in enumerate(zip(items, guides, strict=False), 1):
        # 점수는 보여 주지 않는다 (공고문 표에서 읽은 값이 항상 맞는다고 할 수 없어서). 이름 끝에 남은 "(15)" 같은 배점 표시도 뗀다.
        shown = re.sub(
            r"\s*\(\s*\d+(?:\.\d+)?\s*점?\s*\)\s*$", "", item["name"] or ""
        ).strip()
        title = f"{k}. {shown or item['name']}"
        h = para(title, 13.5, True, "111827", after=1)
        h.paragraph_format.space_before = Pt(10)
        h.paragraph_format.keep_with_next = True
        if item.get("group"):
            grp = re.sub(
                r"\s*\(\s*\d+(?:\.\d+)?\s*점?\s*\)\s*$", "", item["group"]
            ).strip()  # 부문 배점 "(30)"은 보여 주지 않는다
            para(f"평가부문: {grp or item['group']}", 9.5, False, "6B7280", after=3)
        rows = [
            ("쓰는 칸", g["where"]),
            ("꼭 넣을 내용", "\n".join(f"• {m}" for m in g["must"])),
        ]
        if g.get("example"):
            rows.append(("[예시]", g["example"]))
        if g.get("tip"):
            rows.append(("팁", g["tip"]))
        if g.get("mistake"):
            rows.append(("흔한 실수", g["mistake"]))
        ref = item_ref(item)
        if ref:
            rows.append(
                (
                    "공고문 평가기준",
                    ref if len(ref) <= 260 else ref[:260].rstrip() + " …",
                )
            )
        else:  # 근거가 없는 항목은 그 사실을 알린다 (일반 안내를 공고 근거로 착각하지 않게)
            rows.append(
                (
                    "공고문 평가기준",
                    "공고문에서 이 항목의 평가기준을 찾지 못했어요. 위 내용은 일반적인 안내이니, 공고문 원문의 평가표를 꼭 확인하세요.",
                )
            )
        tb = doc.add_table(rows=len(rows), cols=2)
        tb.style = "Table Grid"
        tb.autofit = False
        tb.columns[0].width, tb.columns[1].width = Cm(3.0), Cm(14.0)
        for r_i, (lab, body) in enumerate(rows):
            a, b = tb.rows[r_i].cells
            a.width, b.width = Cm(3.0), Cm(14.0)
            ex = lab == "[예시]"
            shade(
                a,
                "FFEDD5"
                if ex
                else "DCFCE7"
                if lab == "팁"
                else "FEE2E2"
                if lab == "흔한 실수"
                else "DBEAFE",
            )
            if ex:
                shade(b, "F8FAFC")
            lc = (
                "C2410C"
                if ex
                else "15803D"
                if lab == "팁"
                else "B91C1C"
                if lab == "흔한 실수"
                else "1D4ED8"
            )
            fmt(a.paragraphs[0].add_run(lab), 10, True, lc)
            fmt(
                b.paragraphs[0].add_run(body),
                10,
                False,
                ("B45309" if body.startswith("공고문에서 이 항목의") else "334155")
                if lab == "공고문 평가기준"
                else None,
                italic=ex,
            )

    para("", after=6)
    # 사용자에게는 근거 문서 이름·검증 문구·모델 이름 같은 내부 정보를 보이지 않는다(당황스러울 수 있음). 필요한 안내만 남긴다.
    para("작성 가이드라인 안내", 12, True, "111827", after=2)
    para(
        "• 이 문서는 작성 가이드라인입니다. 제출은 공고문 원본의 양식을 이용해 주세요.",
        10,
        after=1,
    )
    if level in ("부분", "없음", "추정"):
        para(
            "• 확인 필요: 위 근거 수준 안내를 참고해 공고문 원문에서 평가 항목을 확인하세요.",
            10,
            False,
            "B45309",
            after=1,
        )
    n_miss = sum(1 for it in items if not item_ref(it))
    if n_miss:
        para(
            f"• 확인 필요: 평가기준을 찾지 못한 항목 {n_miss}개는 공고문 근거 없이 일반적인 안내로 썼어요. 공고문 평가표를 꼭 확인하세요.",
            10,
            False,
            "B45309",
            after=1,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path


# 저장 경로: outputs/guides/<사업명>_작성가이드_<월일_시분초>.docx (파일 이름에 못 쓰는 글자는 _ 로 바꿈).
def out_path(project: str) -> Path:
    safe = re.sub(r'[\\/:*?"<>|]', "_", project)[:60]
    return OUT_DIR / (safe + "_작성가이드_" + time.strftime("%m%d_%H%M%S") + ".docx")


def make_guide(doc_path: Path, use_model=True):
    """문서 하나로 가이드 .docx 를 만들고 요약 정보를 돌려준다 (그래프 없이도 호출 가능)

    랭그래프의 find_doc -> extract -> (fallback) -> write -> build 를 한 함수로 묶은 것. 평가표를 못 찾으면 GENERIC 항목을 쓴다.
    """
    txt = doc_path.read_text(encoding="utf-8", errors="replace")
    project = doc_path.stem
    items, level, note = extract_items(txt, doc_path.name)
    if not items:
        items = [
            {"group": "", "name": n, "score": None, "criteria": c, "elements": ""}
            for n, c in GENERIC
        ]
    guides, model_note = write_guides(project, items, use_model)
    out = out_path(project)
    build_docx(project, level, note, items, guides, model_note, doc_path.name, out)
    return {
        "file": out,
        "level": level,
        "note": note,
        "n_items": len(items),
        "project": project,
    }

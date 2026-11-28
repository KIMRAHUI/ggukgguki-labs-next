"""서식(양식) 예시 추출·빈칸 채우기·docx 생성 모듈."""

from __future__ import annotations

import contextlib
import re
import time
import unicodedata
from pathlib import Path

from engines.final_writer.writer import OUT_DIR, ROOT, _norm, sq


# =====================================================================
# 4-2. 서식(양식) 예시: 서식 구간을 찾아 빈칸을 채우고, 값마다 출처를 표시
# =====================================================================
# 서식 제목 줄을 알아보는 패턴: "[별지 제3호 서식] 일반현황", "<별지서식 1>", "서식 2호" 등을 한 정규식으로 잡는다.
# 그룹1=호수(예: 3, 1-1), 그룹2=같은 줄에 붙은 제목.
FORM_TITLE = re.compile(
    r"^\s*[\[\(<【]?\s*(?:별\s*지(?:\s*서\s*식)?|서\s*식|양\s*식)\s*제?\s*(\d+(?:\s*-\s*\d+)?)\s*호?\s*(?:서\s*식)?\s*[\]\)>】]?\s*(.*)$"
)
# 위 규칙으로 서식을 하나도 못 찾은 공고에만 쓰는 느슨한 규칙: [붙임 1], 【첨부서식-1호】, [별지 서식 - 제1호], [서식 #1], [첨부1], [별첨 2] 등.
# 일부러 마지막에만 쓴다(붙임·첨부·별첨은 서식이 아닌 자료에도 붙어서, 잘 읽던 공고에 섞이면 안 되므로). 표가 없는 구간은 어차피 버려진다.
FORM_TITLE_LOOSE = re.compile(
    r"^\s*[\[\(<【]?\s*(?:별\s*지(?:\s*서\s*식)?|서\s*식|양\s*식|붙\s*임(?:\s*서\s*식)?|첨\s*부(?:\s*서\s*식)?|별\s*첨)\s*[-–#]?\s*제?\s*(\d+(?:\s*-\s*\d+)?(?:\s*의\s*\d+)?)\s*호?\s*(?:서\s*식)?\s*[\]\)>】]?\s*(.*)$"
)
# 한 서식의 최대 줄 수 (다음 서식 제목이 없을 때 문서 끝까지 먹지 않도록 자른다).
MAX_FORM_LINES = 120

# [문서] 값 규칙: 표의 빈칸 라벨에 이 말이 있으면 공고문(data_list.csv)의 사업 정보를 넣는다.  (라벨 키워드, meta 이름)
# 단, 격자 표(머리글이 있는 표)에서는 이 규칙을 끈다: 유사사업 실적표의 "사업명" 열은 이 공고가 아니기 때문.
DOC_RULES = [  # (라벨 키워드, 문서 값 이름)
    (("사업명", "과업명", "용역명", "사업의명칭"), "사업명"),
    (("발주기관", "발주처", "수요기관", "공고기관", "발주부서"), "발주기관"),
    (("공고번호", "입찰공고번호"), "공고번호"),
    (("사업금액", "사업예산", "추정가격", "배정예산"), "사업금액"),
]
# [예시] 값 규칙: 라벨에 이 말이 있으면 이해를 돕는 가상 값을 넣는다.  (라벨 키워드, 가상 값)
# 위에 있는 규칙이 먼저 적용된다(예: "휴대전화"가 "전화"보다 앞). 모든 값에 [예시]를 붙여 가상임을 숨기지 않는다.
FAKE_RULES = [  # (라벨 키워드, 가상 값)
    (("사업자등록번호", "사업자번호", "등록번호"), "000-00-00000"),
    (("법인등록번호",), "000000-0000000"),
    (("대표자", "성명", "담당자", "책임자", "작성자", "신청인"), "홍길동"),
    (
        (
            "회사명",
            "기관명",
            "업체명",
            "상호",
            "법인명",
            "기업명",
            "제안사",
            "제안업체",
            "참가업체",
        ),
        "(주)○○컨설팅",
    ),
    (("직위", "직급"), "팀장"),
    (("부서", "소속"), "사업개발팀"),
    (("휴대전화", "휴대폰", "핸드폰"), "010-0000-0000"),
    (("FAX", "팩스"), "02-000-0001"),
    (("전화", "TEL", "연락처"), "02-000-0000"),
    (("E-mail", "이메일", "메일"), "sample@example.com"),
    (("주소", "소재지"), "서울특별시 ○○구 ○○로 00"),
    (("설립", "창립"), "2010년 1월"),
    (("종업원", "근로자", "인원", "투입"), "00명"),
    (("도입년도", "도입연도", "수행년도", "기준년도", "사업년도"), "2020년"),
    (("자본금", "매출", "금액", "가격", "합계", "계약", "실적", "수주"), "000,000"),
    (("일자", "날짜", "기간", "연월"), "2024년 00월 00일"),
    (("구분",), "본사"),
]
# 서식 이름을 고를 때 버리는 말 ("보여줘", "양식" 등). 가이드용 STOP 과 따로 둔 이유: "표지"는 서식 이름이라 버리면 안 된다.
FORM_STOP = {
    "보여줘",
    "보여",
    "양식",
    "서식",
    "별지",
    "예시",
    "작성",
    "있어",
    "주세요",
    "알려줘",
    "해줘",
    "보여주세요",
    "도",
}
GRID_KEEP = 5  # 격자 표는 머리글 + 이 줄 수까지만 보여 주고 나머지는 생략 표시
GRID_ALL = 25  # 표 줄이 이 수 이하인 서식은 생략하지 않고 전부 보여 준다 (줄마다 내용이 달라 생략하면 정보가 빠짐)
FAKE_LABEL_MAX = 20  # 가상 값 규칙을 적용할 라벨의 최대 길이
SKIP_MARK = "줄 생략)"
# 단위만 있는 칸("명", "원", "(천원)" 등)을 알아보는 패턴. 이런 칸은 라벨이 아니다.
UNIT_ONLY = re.compile(r"^[\s년월일명원%건개점천만억,()~～\-]*$")


# 공고 정보(사업명, 발주기관, 공고번호, 사업금액)를 data_list.csv 에서 파일 이름으로 찾아 가져온다.
# 못 찾으면 파일 이름("기관_사업명")을 쪼개서 대신 쓴다. [문서] 값의 유일한 출처다.
def load_meta(doc_path: Path) -> dict:
    """data_list.csv 에서 이 문서의 사업 정보를 가져옴 (없으면 파일 이름으로 대신)"""
    meta = {}
    stem = unicodedata.normalize("NFC", doc_path.stem)
    org, _, title = stem.partition("_")
    meta["발주기관"], meta["사업명"] = org.strip(), (title or stem).strip()
    try:
        import csv

        with open(
            ROOT / "data" / "data_list.csv", encoding="utf-8-sig", newline=""
        ) as f:
            for row in csv.DictReader(f):
                if (
                    unicodedata.normalize("NFC", Path(row.get("파일명", "")).stem)
                    == stem
                ):
                    meta["사업명"] = row.get("사업명") or meta["사업명"]
                    meta["발주기관"] = row.get("발주 기관") or meta["발주기관"]
                    meta["공고번호"] = (row.get("공고 번호") or "").split(".")[0]
                    amt = row.get("사업 금액") or ""
                    if amt:
                        with contextlib.suppress(ValueError):
                            meta["사업금액"] = f"{int(float(amt)):,}원"
                    break
    except Exception:
        pass
    return {k: v for k, v in meta.items() if v}


# 서식 제목 정리: 마크다운(#)·HTML 태그·"[표]"·글자 사이 공백을 지우고, 제목이 아닌 줄(■ 지침 이름, 즉시, <신설…>)이면 빈 문자열.
def _clean_form_title(t: str) -> str:
    t = re.sub(r"<!--.*?-->|</?u>", "", t)
    t = re.sub(r"^[#\s]+", "", t).strip()
    t = re.sub(r"\s*\[/?표\]\s*", " ", t).strip()
    t = re.split(r"\s+[*※]|\s{3,}", t)[0].strip()
    if (
        t and all(len(x) == 1 for x in t.split()) and len(t.split()) >= 3
    ):  # "입 찰 참 가 신 청 서" -> "입찰참가신청서"
        t = "".join(t.split())
    if (
        re.match(
            r"^(?:즉\s*시$|[<■□◦▶●○❍※\[\-【]|의\s*\d+\]|입찰\s*건명|\[\s*\]|\d+\.\s)", t
        )
        or len(t) < 2
        or len(t) > 40
    ):
        return ""
    if re.search(r"별지\s*제?\s*\d+\s*호|지침|시행규칙", t):
        return ""
    return t


# 로마 숫자 번호 서식: "[Ⅰ-1] 입찰참가신청서" (한국건강가정진흥원). 앞의 규칙들로 하나도 못 찾았을 때만 쓴다.
FORM_TITLE_ROMAN = re.compile(
    r"^\s*[\[【]\s*([ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\s*-\s*\d+)\s*[\]】]\s*(.*)$"
)


def find_forms(lines: list[str]) -> list[dict]:
    """엄격한 제목 규칙으로 찾고, 하나도 없으면 느슨한 규칙(붙임·첨부·별첨)으로 한 번 더 찾는다."""
    strict = _find_forms(lines, FORM_TITLE)
    if strict:
        return strict
    # 느슨한 규칙은 서식이 아닌 자료(목차·목록·산정서·번호 칸 등)도 걸리므로 그런 제목은 뺀다.
    loose = [
        f
        for f in _find_forms(lines, FORM_TITLE_LOOSE)
        if not re.search(
            r"목차|목록|산정서|평가표|정보보호관리|^(?:사업명|순번|입찰공고번호|제안관련\s*서식)$|^\s*$|\(제목 없음\)",
            f["title"],
        )
    ]
    return loose or _find_forms(lines, FORM_TITLE_ROMAN)


def _find_forms(lines: list[str], title_re) -> list[dict]:
    """문서 줄 목록에서 '(별지 제N호 서식) 제목' 구간들을 찾음 (줄 번호는 1부터)

    원리: 서식 제목 줄(FORM_TITLE)을 찾고, 다음 제목 줄 직전까지(또는 최대 MAX_FORM_LINES 줄)를 그 서식의 구간으로 본다.
    표(|) 줄이 하나도 없는 구간은 서식이 아닌 것으로 버린다. 제목은 같은 줄 -> 다음 줄 -> 본문 첫 문장 앞부분 순으로 찾는다.
    같은 호수가 여러 번 나오면 표가 많은 쪽(본문)을 쓴다 (목차에 나온 줄을 버리기 위해).
    """
    heads = []
    for i, line in enumerate(lines):
        # 제목 줄은 짧다: 90자 넘는 줄은 서식 제목이 아니라 문장 속 언급이므로 건너뛴다.
        if len(line) > 90 or not line.strip():
            continue
        m = title_re.match(line)
        if not m:
            continue
        rest = m.group(2).strip()
        # "...를 작성하여야 한다." 같은 문장 끝이거나 너무 길면 제목이 아니라 문장이다.
        if re.search(r"(다|함|음)\.?$", rest) or len(rest) > 60:
            continue  # 문장 속 언급이지 서식 제목이 아님
        title = rest
        if not title:  # 제목이 다음 줄에 있는 경우
            for nxt in lines[i + 1 : i + 4]:
                t = nxt.strip()
                if t and not t.startswith("[") and "|" not in t and len(t) <= 50:
                    title = t
                    break
            if (
                not title
            ):  # 본문 첫 문장 앞부분이 제목인 경우 (예: "보안 서약서(...) 본인은 ...")
                for nxt in lines[i + 1 : i + 4]:
                    t = re.sub(r"^\[표\]\s*", "", nxt.strip())
                    if len(t) > 50 and "|" not in t[:40] and not t.startswith("["):
                        cut = re.search(
                            r"\s(?:본인|본\s*업체|귀\s|아래|다음|위\s|이\s)|\s{2,}",
                            t[4:],
                        )
                        title = (
                            t[: 4 + cut.start()]
                            if cut and cut.start() <= 40
                            else t[:25]
                        ).strip()
                        break
        # 제목 정리: 표 칸 구분자(|)가 섞였으면 마지막 칸만 쓰고, 앞의 "."와 뒤의 쪽번호 숫자를 지운다.
        if "|" in title:
            title = ([x.strip() for x in title.split("|") if x.strip()] or [""])[-1]
        title = re.sub(r"\s+\d{1,3}$", "", title.lstrip(". ").strip())
        title = _clean_form_title(title)
        if (
            not title
        ):  # 제목 후보가 이상하면 뒤쪽 몇 줄에서 제대로 된 제목을 다시 찾는다
            for nxt in lines[i + 1 : i + 7]:
                c = _clean_form_title(
                    nxt.strip().split("|")[0]
                    if "|" in nxt and nxt.strip().startswith("|") is False
                    else nxt.strip()
                )
                if c and "|" not in c:
                    title = c
                    break
        heads.append(
            {
                "no": re.sub(r"\s+", "", m.group(1)),
                "title": title or "(제목 없음)",
                "start": i,
            }
        )
    forms = []
    for k, h in enumerate(heads):
        end = heads[k + 1]["start"] if k + 1 < len(heads) else len(lines)
        end = min(end, h["start"] + MAX_FORM_LINES)
        body = lines[h["start"] : end]
        n_rows = sum(1 for ln in body if "|" in ln)
        forms.append({**h, "end": end, "n_rows": n_rows})
    # 표 줄이 없는 구간(목차 줄 등)은 제외.
    forms = [f for f in forms if f["n_rows"] >= 1]
    # 같은 호수가 여러 번 나오면 표가 많은 쪽만 남긴다.
    by_no: dict[str, dict] = {}
    for f in forms:  # 같은 호수가 여러 번 나오면 표가 많은 쪽을 씀
        if f["no"] not in by_no or f["n_rows"] > by_no[f["no"]]["n_rows"]:
            by_no[f["no"]] = f
    return sorted(by_no.values(), key=lambda f: f["start"])


# 서식을 못 골랐을 때 "그런 서식은 이 공고에 없다"고 말할 수 있는 경우를 찾는다 -> 없는 서식 이름 또는 None.
# 말할 수 있는 경우: ① "N번"이 목록 개수를 넘음 ② "제N호"가 없음 ③ 서식 종류 낱말(표지·위임장·확약서 등)이 어느 서식 제목에도 없음.
# 사업명만 말한 일반 요청("서식 보여줘")은 해당하지 않아 목록만 보여 준다 (없다고 잘못 말하지 않기 위해).
_FORM_KIND = (
    "표지",
    "위임장",
    "확약서",
    "서약서",
    "신청서",
    "각서",
    "동의서",
    "조직도",
    "이력서",
    "확인서",
    "청렴",
    "보안",
    "개인정보",
)


def missing_form_word(forms: list[dict], message: str):
    m = re.search(r"(\d+)\s*번", message)
    if m and int(m.group(1)) > len(forms):
        return f"{m.group(1)}번"
    m = re.search(r"제\s*(\d+(?:-\d+)?)\s*호", message)
    if m and all(f["no"] != m.group(1) for f in forms):
        return f"제{m.group(1)}호"
    for k in _FORM_KIND:
        if k in message and not any(k in sq(f["title"]) for f in forms):
            return k
    return None


def pick_form(forms: list[dict], message: str):
    """질문에서 어떤 서식인지 고름 -> (서식 or None)

    우선순위: "3번"(목록 순서) -> "제3호"(호수) -> 제목과 겹치는 단어(2글자 이상 겹쳐야 인정). 못 고르면 None -> 목록을 보여 줌.
    """
    m = re.search(r"(\d+(?:-\d+)?)\s*번", message)
    if m and 1 <= int(m.group(1).split("-")[0]) <= len(forms) and "-" not in m.group(1):
        return forms[int(m.group(1)) - 1]
    m = re.search(
        r"([ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+\s*-\s*\d+)", message
    )  # 로마 숫자 번호: "Ⅰ-1", "제Ⅰ-1호"
    if m:
        for f in forms:
            if sq(f["no"]) == sq(m.group(1)):
                return f
    m = re.search(r"제?\s*(\d+(?:-\d+)?)\s*호", message)
    if m:
        for f in forms:
            if f["no"] == m.group(1):
                return f
    toks = []
    for t in re.findall(r"[0-9a-z가-힣]{2,}", _norm(message)):
        if t not in FORM_STOP:
            toks.append(t)
            # 조사를 뗀 단어도 같이 비교한다 (예: "표지도" -> "표지").
            if (
                len(t) >= 3 and t[-1] in "도는은을를만이가"
            ):  # 조사 떼고도 비교 (예: 표지도 -> 표지)
                toks.append(t[:-1])
    best, best_s = None, 0
    for f in forms:
        title = sq(f["title"])
        sc = sum(len(t) for t in toks if t in title)
        if sc > best_s:
            best, best_s = f, sc
    return best if best_s >= 2 else None


# 라벨 정리: 앞의 번호("1)", "(2)")를 지우고 공백을 없앤다.
def _clean_label(c: str) -> str:
    c = re.sub(r"^\s*[\(\[]?\d+[\)\]\.]\s*", "", c)
    return sq(c)


def _lookup(label: str, meta: dict):
    """라벨 하나에 넣을 값을 찾는다 -> (값, "문서"|"예시") 또는 None.

    순서: DOC_RULES(공고문 값) -> FAKE_RULES(가상 값). 20자 넘는 긴 칸은 문장이지 라벨이 아니라서 가상 값을 넣지 않는다
    (체크리스트 문장에 "사업개발팀"이 들어가던 오류를 막는 장치).
    """
    for keys, name in DOC_RULES:
        if any(k in label for k in keys) and name in meta:
            return meta[name], "문서"
    if len(label) > FAKE_LABEL_MAX:  # 체크리스트 문장 같은 긴 칸은 라벨이 아님
        return None
    for keys, val in FAKE_RULES:
        if any(k.lower() in label.lower() for k in keys):
            return val, "예시"
    return None


def fill_form_base(lines: list[str], meta: dict):
    """서식 구간의 표 줄을 읽어 빈칸을 채운다 -> (출력 줄 목록, 원문 주석 줄 목록, 개수 집계).

    원리: 줄을 | 로 나눈 칸마다
      - 내용이 있으면 그대로 둔다 (원문 라벨/안내).
      - 비어 있으면 왼쪽에서 가장 가까운 라벨 -> 같은 열의 머리글 -> 더 왼쪽 라벨 순으로 규칙(_lookup)을 찾아
        "값 [문서]" 또는 "값 [예시]"를 넣고, 규칙이 없으면 "[직접 작성: 라벨]"로 남긴다.
    격자 표(머리글 줄이 있는 표)는 머리글 + 앞 GRID_KEEP 줄만 보여 주고 나머지는 "N줄 생략" 한 줄로 줄인다.
    """
    out, notes = [], []
    count = {"문서": 0, "예시": 0, "작성": 0}
    header: list[str] = []
    tbl_rows, skipped, skip_idx = 0, 0, None
    show_all = sum(1 for x in lines if "|" in x) <= GRID_ALL  # 작은 표는 생략하지 않음
    for raw in lines:
        line = raw.strip()
        if not line or line in ("[표]", "[/표]"):
            if line == "[/표]":
                header = []
                tbl_rows, skipped, skip_idx = 0, 0, None
            continue
        # 표가 아닌 줄: "※", "주)", "*" 등으로 시작하면 원문 주석으로 모아서 답변 끝에 보여 준다. 나머지는 버린다.
        if "|" not in line:
            # "(단위 : 천원)" 같은 단위 표기 줄은 금액 예시(000,000)를 읽는 데 필요하므로 본문에 그대로 남긴다.
            if len(line) <= 40 and re.match(r"^[(\[]?\s*단위\s*[:：]", line):
                out.append(line)
                continue
            if line.startswith(("※", "주)", "주 )", "*", "○ 주", "※")) or re.match(
                r"^\d+\.\s", line
            ):
                notes.append(line[:200])
            continue
        if line.startswith("|"):
            line = line.strip().strip("|")
            if re.fullmatch(r"[\s|:\-]*", line):
                continue
        cells = [c.strip() for c in line.split("|")]
        # 머리글 인식: 표의 첫 줄이 3칸 이상 차 있고 중간에 빈 칸이 없으면 격자 표의 머리글로 본다. [/표] 에서 초기화.
        if (
            not header
            and sum(1 for c in cells if c) >= 3
            and not any(not c for c in cells[1:])
        ):
            header = [_clean_label(c) for c in cells]
        # 격자 표 반복 줄 요약: 머리글 + GRID_KEEP 줄까지만 채우고, 나머지는 한 줄로 합친다 (같은 [직접 작성] 안내가 수백 번 반복되는 것을 막음).
        # 요약 줄의 숫자는 루브릭 채점(check_form_answer)이 구조 일치를 계산할 때 쓴다.
        if header:
            tbl_rows += 1
            if (
                tbl_rows > GRID_KEEP + 1 and not show_all
            ):  # 큰 표에서 같은 형식의 반복 줄은 생략
                skipped += 1
                if skip_idx is None:
                    out.append("")
                    skip_idx = len(out) - 1
                out[skip_idx] = f"• … (같은 형식이 반복되는 {skipped}{SKIP_MARK}"
                continue
        filled = []
        prev_fill = None
        for i, c in enumerate(cells):
            # "라벨 | 명" 처럼 단위만 있는 칸은 앞 칸의 라벨로 값을 만든다 (예: 상시근로자수 | 명 -> 00명 [예시]).
            if (
                c
                and sq(c) in ("년월", "명", "원", "천원", "건")
                and i > 0
                and cells[i - 1]
            ):
                hit = _lookup(
                    _clean_label(cells[i - 1]), meta
                )  # 예: 상시근로자수 | 명  ->  00명
                if hit and hit[1] == "예시":
                    filled.append(f"{hit[0]} [예시]")
                    count["예시"] += 1
                    continue
            if c:
                filled.append(c)
                continue
            if i == 0:
                filled.append("")
                continue
            # (아래 규칙 찾기) 왼쪽의 숫자/단위뿐인 칸은 라벨이 아니므로 제외한다.
            # 왼쪽에서 가장 가까운 라벨 -> 같은 칸의 머리글 -> 더 왼쪽 라벨 순으로 규칙을 찾음
            lefts = [
                _clean_label(x)
                for x in cells[:i]
                if x and not UNIT_ONLY.match(x) and not re.fullmatch(r"\d+", sq(x))
            ]
            cand = (
                ([lefts[-1]] if lefts else [])
                + ([header[i]] if i < len(header) and header[i] else [])
                + lefts[:-1][::-1]
            )
            # 바로 왼쪽 칸이 라벨이면(예: "업 종 |  ") 그 라벨이 기준이다. 더 먼 왼쪽 라벨(사업자번호)의 값을 대신 넣지 않는다.
            if (
                i > 0
                and cells[i - 1]
                and not UNIT_ONLY.match(cells[i - 1])
                and not re.fullmatch(r"\d+", sq(cells[i - 1]))
            ):
                cand = (
                    cand[:1] + cand[1:2]
                    if (i < len(header) and header[i])
                    else cand[:1]
                )
            hit = None
            for lab in cand:
                hit = _lookup(
                    lab, {} if header else meta
                )  # 격자 표(실적표 등)의 '사업명'은 이 공고가 아님
                if hit:
                    break
            if hit:
                # 같은 라벨의 같은 값이 연속 칸에 반복되면 두 번째부터 비운다 (예: 병합된 칸). 000 으로 시작하는 숫자 예시는 칸마다 채운다.
                same = (
                    bool(filled)
                    and prev_fill is not None
                    and prev_fill == (lab, hit[0])
                )
                if same and not hit[0].startswith(
                    "000"
                ):  # 같은 라벨의 값을 여러 칸에 반복해 채우지 않음
                    filled.append("")
                else:
                    filled.append(f"{hit[0]} [{hit[1]}]")
                    count[hit[1]] += 1
                    prev_fill = (lab, hit[0])
            elif lefts or (i < len(header) and header[i]):
                # 규칙이 없는 칸: 격자 표는 머리글 이름으로, 일반 표는 왼쪽 라벨로 "[직접 작성: 이름]"을 남긴다.
                ph = (
                    header[i] if (i < len(header) and header[i]) else lefts[-1]
                )  # 격자 표는 머리글 이름으로 안내
                if prev_fill == ("작성", ph) and not (i < len(header) and header[i]):
                    filled.append("")
                else:
                    filled.append(f"[직접 작성: {ph}]")
                    count["작성"] += 1
                    prev_fill = ("작성", ph)
            else:
                filled.append("")
        out.append(
            "• " + " | ".join(filled).rstrip(" |")
        )  # 끝의 빈 칸("| |")은 지움 (예: E-mail 줄)
    return out, notes, count


# 머리글만 있는 표(예: 별지 제2호 수용여부 참조표)는 원문이 빈 양식이라 채울 칸이 없어 머리글 한 줄만 나온다.
# 이때 머리글 이름으로 가상 예시 행 2줄을 붙인다. 모든 값에 [예시]가 붙고, 이름을 모르는 머리글은 [직접 작성: 머리글]로 남긴다.
EXAMPLE_ROWS = [  # (머리글 키워드, 첫째 예시 행 값, 둘째 예시 행 값)
    (("제안요청내용", "요구사항", "요청내용"), "SFR-001 사용자 인증 기능", "추가제안"),
    (("수용",), "수용", "수용"),
    (
        ("제안내용", "제안 내용", "응답"),
        "공동인증서 기반 로그인 구현",
        "실시간 모니터링 화면 추가 제공",
    ),
    (("쪽", "페이지", "page"), "12쪽", "15쪽"),
    (("비고",), "해당 없음", "원문 주석 2항 참고"),
]


def _example_for(header: str, row: int):
    h = header.replace(" ", "")
    for keys, v1, v2 in EXAMPLE_ROWS:
        if any(k.replace(" ", "") in h for k in keys):
            return f"{(v1, v2)[row]} [예시]", "예시"
    return f"[직접 작성: {header}]", "작성"


def _header_only_grids(lines: list[str]) -> list[list[str]]:
    """[표] 블록 중 '내용 있는 칸 3개 이상, 가운데 빈 칸 없음'인 줄이 하나뿐인 표의 머리글 칸 목록"""
    grids, block = [], []
    for raw in lines:
        t = raw.strip()
        if t == "[표]":
            block = []
        elif t == "[/표]":
            rows = [b for b in block if "|" in b]
            if len(rows) == 1:
                cells = [c.strip() for c in rows[0].strip().strip("|").split("|")]
                if sum(1 for c in cells if c) >= 3 and all(cells[1:]):
                    grids.append(cells)
            block = []
        else:
            block.append(t)
    return grids


def fill_form(lines: list[str], meta: dict):
    """fill_form_base 의 결과에, 머리글만 있는 표라면 가상 예시 행 2줄을 머리글 아래에 붙인다."""
    out, notes, count = fill_form_base(lines, meta)
    out = list(out)
    for cells in _header_only_grids(lines):
        head_line = "• " + " | ".join(cells).rstrip(" |")
        if head_line not in out:
            continue
        at = out.index(head_line) + 1
        for r in range(2):
            vals = [_example_for(h, r) for h in cells]
            out.insert(at + r, "• " + " | ".join(v for v, _ in vals))
            for _, kind in vals:
                count[kind] += 1
    return out, notes, count


# ---------------------------------------------------------------------
# 서식 예시 .docx: "워드로", "docx", "파일", "다운로드" 같은 말이 있을 때만 만든다 (질문마다 파일이 쌓이지 않게).
# 구성: 제목 -> 안내 상자(가상 값 경고) -> 서식 본문(\" | \" 로 이어진 줄은 표로) -> 값 표시 개수·출처.
# 값 표시는 색으로 구분한다: [문서] 초록 / [예시] 주황 / [직접 작성: …] 파랑.
# ---------------------------------------------------------------------
FORM_FILE_WORDS = ("docx", "워드", "파일", "다운로드", "내려받", "문서로")
_MARK_COLOR = re.compile(r"(\[문서\]|\[예시\]|\[직접 작성[^\]]*\])")


def wants_form_file(message: str) -> bool:
    m = message.lower()
    return any(w in m for w in FORM_FILE_WORDS)


def form_out_path(project: str, title: str) -> Path:
    safe = re.sub(r'[\\/:*?"<>|]', "_", f"{project}_{title}")[:70]
    return OUT_DIR / (safe + "_작성예시_" + time.strftime("%m%d_%H%M%S") + ".docx")


def build_form_docx(
    project: str, title: str, body: list[str], footer: list[str], path: Path
):
    """서식 예시를 .docx 로 저장한다. body=서식 본문 줄들, footer=값 표시 개수·출처·경고 줄들."""
    try:
        from docx import Document
        from docx.oxml.ns import qn
        from docx.shared import Cm, Pt, RGBColor
    except ImportError as e:
        raise RuntimeError(
            "python-docx 가 필요합니다: uv pip install python-docx"
        ) from e
    FONT = "맑은 고딕"
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin = sec.bottom_margin = Cm(1.8)

    def fmt(run, size=10.5, bold=False, color=None):
        run.font.name = FONT
        run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        run.font.size = Pt(size)
        run.bold = bold
        if color:
            run.font.color.rgb = RGBColor.from_string(color)

    def write_marked(par, text, size=10.5):
        """[문서]/[예시]/[직접 작성] 표시만 색을 입혀서 쓴다."""
        for piece in _MARK_COLOR.split(text):
            if not piece:
                continue
            color = (
                "047857"
                if piece == "[문서]"
                else "B45309"
                if piece == "[예시]"
                else "1D4ED8"
                if piece.startswith("[직접 작성")
                else None
            )
            fmt(par.add_run(piece), size, bold=bool(color), color=color)

    h = doc.add_paragraph()
    fmt(h.add_run(f"{title} 작성 예시 (참고용)"), 16, True)
    sub = doc.add_paragraph()
    fmt(sub.add_run(project), 10, False, "6B7280")
    note = doc.add_paragraph()
    fmt(
        note.add_run(
            "[예시] 값은 이해를 돕기 위한 가상 내용입니다. 제출 전에 우리 회사 정보로 바꿔 쓰세요. "
            "[문서]는 공고문에서 가져온 값, [직접 작성]은 회사 정보를 넣어야 하는 칸입니다."
        ),
        10,
        False,
        "92400E",
    )
    note2 = doc.add_paragraph()
    fmt(
        note2.add_run(
            "이 문서는 칸 구성과 쓰는 요령을 보여 주는 참고용 작성 예시이며, 공식 서식과 똑같지 않습니다. "
            "실제 제출은 공고문에 첨부된 원본 서식으로 하세요."
        ),
        10,
        True,
        "92400E",
    )

    grid = []  # 연속된 " | " 줄을 모아 표로 만든다.

    def flush():
        if not grid:
            return
        width = max(len(r) for r in grid)
        tb = doc.add_table(rows=0, cols=width)
        tb.style = "Table Grid"
        for r in grid:
            cells = tb.add_row().cells
            for j in range(width):
                write_marked(cells[j].paragraphs[0], r[j] if j < len(r) else "", 9.5)
        doc.add_paragraph()
        grid.clear()

    for ln in body:
        raw = ln.lstrip("•").strip()
        if " | " in raw:
            grid.append([c.strip() for c in raw.split(" | ")])
            continue
        flush()
        if raw:
            write_marked(doc.add_paragraph(), raw)
    flush()
    for ln in footer:
        if ln.strip():
            write_marked(doc.add_paragraph(), ln, 9.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))


# 서식 번호 표기: 숫자면 "별지 제N호", 로마 숫자 등(Ⅰ-1)이면 원문 표기 그대로 "[Ⅰ-1]".
def form_label(no: str) -> str:
    return f"별지 제{no}호" if no[:1].isdigit() else no


def form_example(doc_path: Path, message: str) -> str:
    """서식 예시 답변 문자열을 만든다 (서식을 못 고르면 서식 목록을 보여 준다)

    답변 끝에는 값 표시 개수([문서]/[예시]/[직접 작성]), 출처 줄 번호, 가상 값 경고를 붙인다.
    서식 목록 답변에는 "문서: 파일명" 줄을 넣어서, 다음 턴(번호만 말해도)에 어느 공고인지 이어지게 한다.
    """
    txt = doc_path.read_text(encoding="utf-8", errors="replace")
    lines = txt.split("\n")
    meta = load_meta(doc_path)
    project = meta.get("사업명", doc_path.stem)
    forms = find_forms(lines)
    if not forms:
        return (
            f"{project} 문서에서 서식(별지) 구간을 찾지 못했어요. "
            f"제출 서식은 공고문 원문의 '제안서 작성 지침'이나 '제출서류' 부분을 확인해 주세요."
        )
    f = pick_form(forms, message)
    if f is None:
        # 특정 서식을 콕 집어 물었는데(예: "위임장", "7번", "제30호") 이 공고에 없으면, 없다고 먼저 알리고 있는 서식 목록을 보여 준다.
        miss = missing_form_word(forms, message)
        head = f"요청하신 '{miss}' 서식은 이 공고에 없어요.\n" if miss else ""
        listing = "\n".join(
            f"{k}. [{form_label(x['no'])}] {x['title']}"
            for k, x in enumerate(forms[:20], 1)
        )
        more = f"\n(외 {len(forms) - 20}개)" if len(forms) > 20 else ""
        return (
            f"{head}{project}에는 서식이 {len(forms)}개 있어요. 어떤 서식의 작성 예시를 볼까요?\n"
            f"{listing}{more}\n번호나 이름으로 알려 주세요. (예: 2번, 일반현황) Word 파일로 받으려면 '2번 워드로'처럼 말해 주세요.\n문서: {doc_path.name}"
        )
    body, notes, count = fill_form(lines[f["start"] : f["end"]], meta)
    parts = [
        f"{project}의 [{form_label(f['no'])}] {f['title']} 작성 예시예요.",
        "참고용 작성 예시예요. 공식 서식과 똑같지는 않으니, 제출은 공고문에 첨부된 원본 서식으로 해 주세요.",
        "",
    ]
    parts += body or ["(이 서식에서 채울 빈칸을 찾지 못했어요. 원문을 확인해 주세요.)"]
    if notes:
        parts += ["", "원문 주석"] + [f"- {n}" for n in notes[:6]]
    footer = [
        f"값 표시: [문서] 공고문에서 가져온 값 {count['문서']}개 · [예시] 이해를 돕는 가상 값 {count['예시']}개 · "
        f"[직접 작성] 회사 정보를 넣어야 하는 칸 {count['작성']}개",
        f"출처: {doc_path.name}, 원문 {f['start'] + 1}~{f['end']}줄",
        "※ [예시] 값은 가상이에요. 제출 전에 우리 회사 정보로 바꿔 쓰세요. 제출은 원본 서식을 이용하세요.",
    ]
    parts += [""] + footer
    # "워드로/파일로" 요청이면 .docx 도 만들고, 답변에 "파일: 경로" 줄을 붙인다 (화면이 이 줄을 보고 다운로드 카드를 보여 준다).
    if wants_form_file(message) and body:
        try:
            path = form_out_path(project, f["title"])
            # 문서 맨 위 안내문에 같은 설명이 있으니, 아래쪽 범례·출처·경고 줄은 넣지 않는다.
            docx_footer: list[str] = []
            build_form_docx(
                project,
                f"[{form_label(f['no'])}] {f['title']}",
                body,
                docx_footer,
                path,
            )
            parts += [
                "",
                f"파일: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}",
            ]
        except Exception as e:  # 파일 만들기에 실패해도 글 답변은 그대로 준다
            parts += ["", f"(docx 파일은 만들지 못했어요: {type(e).__name__})"]
    return "\n".join(parts)

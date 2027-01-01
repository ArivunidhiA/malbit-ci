"""Public Korean manufacturing/quality confusion vocabulary for sidecar/term_repair.py.

Each key is the term that was actually said; each list holds forms speech recognition
is known or likely to write instead. An empty list still lets term_repair fix a near-miss
of a 3+ syllable term. Forms are matched whole-word only and never in front of or inside a
number, part number or protected term.

Plain data on purpose: a module under sidecar/ ships inside the packaged app, while the
glossary directory is a fixed signed set. No imports, no I/O.
"""

SCHEMA = 1

TERMS: dict[str, list[str]] = {
    "오링": ["5링", "오륑"],
    "육안검사": ["인간검사", "유관검사", "인간 검사", "유관 검사", "육관검사", "6안검사", "6안 검사"],
    "고온": ["고운"],
    "저온": ["저운"],
    "고온시험": ["고운시험"],
    "저온시험": ["저운시험"],
    "라이프": ["나이프"],
    "투자비": ["투잡이"],
    "금형": ["금영"],
    "사출": ["4출"],
    "치공구": ["치고구", "치공규"],
    "초도품": ["초도푼", "초도 품"],
    "불량률": ["불량율", "불량뉼"],
    "수율": ["수률"],
    "공정능력": [],
    "체결": ["채결"],
    "토크": ["토그"],
    "압입": ["압잎"],
    "용접": ["용점"],
    "도장": ["도창"],
    "출하검사": ["출아검사"],
    "수입검사": ["수익검사"],
    "외관검사": ["왜관검사"],
    "전수검사": ["천수검사"],
    "부적합": ["부적함"],
    "부적합품": ["부적함품"],
    "시정조치": ["시정초치"],
    "재발방지": ["제발방지"],
    "검교정": ["검교장"],
    "기밀시험": ["기밀시엄"],
    "리크 테스트": ["릭 테스트", "리그 테스트"],
    "게이지": ["계이지", "게이즈"],
    "매니폴드": ["메니폴드", "매니 폴드"],
    "변경점": [],
    "양산": [],
}

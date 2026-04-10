"""
오늘 밥 뭐 해먹지? — seed.yaml 기준 별도 앱
- Streamlit 단계형 UI(하이브리드)
- LangGraph: 이벤트 기반 서브플로(메뉴 추천 생성 / 레시피 ReAct)
- ReAct: 레시피 단계만 create_react_agent (draft_recipe, pantry_substitute_tip, web_search 스텁)
- 재추천: 동일 단계에서 최대 1회

실행: streamlit run what_to_eat.py
"""
from __future__ import annotations

import html
import os
import re
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from typing_extensions import TypedDict

load_dotenv()


def _llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-5-mini")


# ----- Ontology: MealPlanningSession (seed.yaml) -----


class MealSeedState(TypedDict, total=False):
    session_id: str
    main_ingredient: str
    cuisine_category: str
    suggested_dishes: list[str]
    chosen_dish: str
    retry_suggest_count: int
    workflow_phase: str
    recipe_markdown: str
    messages_or_agent_state: object
    event: str
    servings: int


# ----- Tools -----


@tool
def suggest_dishes(main_ingredient: str, cuisine_style: str) -> str:
    """주재료와 요리 카테고리(한식/일식/양식/중식/분식/간편식 등)에 맞춰 3가지 메뉴를 한 줄씩 추천합니다."""
    llm = _llm()
    p = f"""주재료: {main_ingredient}, 스타일: {cuisine_style}.
한국어로 메뉴 후보 정확히 3개만 제시하세요. 각 줄 형식: 번호) 한글 메뉴명 — 한 줄 설명
다른 말은 하지 마세요."""
    return (llm.invoke(p)).content or ""


@tool
def draft_recipe(dish_name: str, main_ingredient: str, cuisine_style: str, servings: int = 2) -> str:
    """선택된 요리에 대한 재료 목록과 단계별 조리법을 마크다운으로 작성합니다."""
    llm = _llm()
    p = f"""요리: {dish_name}, 주재료: {main_ingredient}, 스타일: {cuisine_style}, {servings}인분.
마크다운으로: ## 재료, ## 조리 순서 (번호 목록), ## 팁. 한국어, 현실적인 분량."""
    return (llm.invoke(p)).content or ""


@tool
def pantry_substitute_tip(ingredient: str, context: str = "") -> str:
    """집에 없을 때 대체 재료·간단 변형 아이디어를 짧게 제안합니다."""
    llm = _llm()
    p = f"""재료: {ingredient}. 맥락: {context or "없음"}
2~4문장 한국어로 대체·팁만."""
    return (llm.invoke(p)).content or ""


@tool
def web_search_recipe_stub(query: str) -> str:
    """웹에서 레시피·재료 정보를 검색합니다. (MVP: 실제 API 연결 전 스텁)"""
    return (
        "[검색 스텁] 아직 외부 검색 API가 연결되지 않았습니다. "
        f"요청 쿼리: «{query}». 실제 연동 시 이 도구로 요약 결과를 붙입니다."
    )


RECIPE_TOOLS = [draft_recipe, pantry_substitute_tip, web_search_recipe_stub]

RECIPE_REACT_PROMPT = """당신은 주방 코치입니다. 반드시 도구를 사용하세요.
1) 먼저 `draft_recipe`로 본 레시피를 완성합니다.
2) 사용자가 대체 재료를 묻거나 재료가 애매하면 `pantry_substitute_tip`을 호출할 수 있습니다.
3) 웹에서 영감이 필요하면 `web_search_recipe_stub`을 호출해 스텁 안내를 확인할 수 있습니다(현재는 플레이스홀더).
4) 마지막에 한국어로 짧게 격려 한 마디를 덧붙이세요."""


def _parse_three_dishes(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    names: list[str] = []
    for ln in lines:
        m = re.match(r"^[123]\)\s*(.+?)(?:\s[—\-–]\s|$)", ln)
        if m:
            names.append(m.group(1).strip())
        elif re.match(r"^\d+\.", ln):
            names.append(re.sub(r"^\d+\.\s*", "", ln).split("—")[0].split("-")[0].strip())
    if len(names) >= 3:
        return names[:3]
    return [ln[:40] for ln in lines[:3]] if lines else ["메뉴 A", "메뉴 B", "메뉴 C"]


# ----- LangGraph nodes -----


def _node_generate_suggestions(state: MealSeedState) -> MealSeedState:
    raw = suggest_dishes.invoke(
        {
            "main_ingredient": state.get("main_ingredient") or "",
            "cuisine_style": state.get("cuisine_category") or "간편식",
        }
    )
    dishes = _parse_three_dishes(raw)
    return {
        "suggested_dishes": dishes,
        "event": "",
    }


def _node_recipe_react(state: MealSeedState) -> MealSeedState:
    agent = _build_recipe_react_agent()
    dish = state.get("chosen_dish") or "요리"
    ing = state.get("main_ingredient") or ""
    cu = state.get("cuisine_category") or ""
    servings = int(state.get("servings") or 2)
    msg = (
        f"요리명: {dish}, 주재료: {ing}, 스타일: {cu}, {servings}인분. "
        "반드시 draft_recipe 호출 시 servings 인자를 이 인분 수로 맞추세요. "
        "필요하면 pantry_substitute_tip을 사용하세요. "
        "한 번은 web_search_recipe_stub를 호출해 스텁 메시지를 확인해도 됩니다."
    )
    out = agent.invoke({"messages": [HumanMessage(content=msg)]})
    final = ""
    for m in out["messages"]:
        if m.type == "ai" and m.content:
            final = str(m.content)
    recipe_body = final
    for m in reversed(out["messages"]):
        if m.type == "tool" and (m.name or "") == "draft_recipe":
            recipe_body = str(m.content or recipe_body)
            break
    return {
        "recipe_markdown": recipe_body,
        "messages_or_agent_state": out,
        "workflow_phase": "done",
        "event": "",
    }


def _route_event(state: MealSeedState) -> str:
    ev = (state.get("event") or "").strip()
    if ev == "generate_suggestions":
        return "suggest"
    if ev == "run_recipe":
        return "recipe_react"
    return END


@st.cache_resource
def _build_recipe_react_agent():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 없습니다.")
    return create_react_agent(_llm(), RECIPE_TOOLS, prompt=RECIPE_REACT_PROMPT)


@st.cache_resource
def build_meal_seed_graph():
    g = StateGraph(MealSeedState)
    g.add_node("suggest", _node_generate_suggestions)
    g.add_node("recipe_react", _node_recipe_react)
    g.add_conditional_edges(
        START,
        _route_event,
        {"suggest": "suggest", "recipe_react": "recipe_react", END: END},
    )
    g.add_edge("suggest", END)
    g.add_edge("recipe_react", END)
    return g.compile()


# ----- Streamlit — 서비스 정의 -----

SERVICE_NAME = "오밥뭐?"
SERVICE_TAGLINE = "재료와 취향만 알려주세요. 메뉴 추천부터 레시피 초안까지 한 번에!"
SERVICE_VERSION = "1.0.0"
SERVICE_LOCALE = "KR"

PHASE_ORDER = ["ingredient", "category", "suggest", "confirm", "done"]
PHASE_LABELS = {
    "ingredient": "재료",
    "category": "스타일",
    "suggest": "메뉴",
    "confirm": "확인",
    "done": "레시피",
}

CUISINES = ["한식", "일식", "양식", "중식", "분식", "간편식/아무거나"]

# 히어로 제목: 순환하는 음식 이모지
HERO_TITLE_SUFFIX = " 오늘 밥 뭐 해먹지?"
HERO_FOOD_EMOJIS: tuple[str, ...] = (
    "🥘",
    "🍜",
    "🍱",
    "🥟",
    "🍳",
    "🥗",
    "🌮",
    "🍕",
    "🍚",
    "🥙",
    "🍲",
    "🍖",
    "🥩",
    "🍣",
    "🍛",
    "🍝",
    "🥞",
    "🧆",
)
HERO_EMOJI_SLOT_S = 0.4

# 카테고리별 빠른 선택 (같은 항목을 여러 번 눌러 중복 추가 가능)
def _hero_h1_html() -> str:
    """히어로 h1: 순환 애니메이션 이모지 + 제목 텍스트."""
    spans = "".join(
        f'<span style="animation-delay:{i * HERO_EMOJI_SLOT_S:.3f}s">{e}</span>'
        for i, e in enumerate(HERO_FOOD_EMOJIS)
    )
    return (
        '<span class="hero-emoji-cycle" role="img" aria-label="음식 아이콘 순환">'
        f"{spans}</span>{html.escape(HERO_TITLE_SUFFIX)}"
    )


INGREDIENT_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "육류·가공육": (
        "닭가슴살",
        "소고기",
        "돼지고기",
        "베이컨",
        "햄",
        "소시지",
        "다진고기",
    ),
    "해산물": (
        "생선",
        "연어",
        "고등어",
        "새우",
        "오징어",
        "멸치",
        "참치캔",
        "꽁치",
    ),
    "달걀·유제품": ("계란", "우유", "치즈", "버터"),
    "채소": (
        "감자",
        "양파",
        "당근",
        "대파",
        "마늘",
        "브로콜리",
        "애호박",
        "시금치",
        "상추",
        "버섯",
        "무",
        "배추",
    ),
    "곡물·면·빵": ("밥", "떡", "라면", "소면", "파스타", "빵", "또띠아", "냉동만두"),
    "장류": ("된장", "고추장", "간장", "쌈장"),
    "기타": ("김", "김치", "단호박", "옥수수"),
}


def _inject_app_css() -> None:
    st.markdown(
        """
<style>
  @import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700&display=swap");
  :root {
    --brand: #F9F3DC;
    --brand-mid: #F9F3DC;
    --brand-deep: #F9F3DC;
    --on-brand: #1c1917;
    --brand-soft: #FFF6E0;
    --brand-muted: #A16207;
  }
  html, body, [class*="stApp"] {
    font-family: "Plus Jakarta Sans", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
  }
  .block-container { padding-top: 3rem !important; padding-bottom: 3rem !important; max-width: 720px; }
  .stButton > button[kind="primary"],
  .stButton > button[kind="primary"]:hover,
  .stButton > button[kind="primary"]:focus {
    background-color: var(--brand) !important;
    color: var(--on-brand) !important;
    border: 1px solid rgba(28, 25, 23, 0.12) !important;
    font-weight: 600 !important;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: var(--brand-mid) !important;
    filter: brightness(0.98);
  }
  .svc-hero {
    background: linear-gradient(135deg, var(--brand) 0%, var(--brand-mid) 48%, var(--brand-deep) 100%);
    color: var(--on-brand);
    border-radius: 16px;
    padding: 1.5rem 1.5rem 1.35rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 5px 12px rgba(255, 203, 91, 0.45);
    border: 1px solid rgba(28, 25, 23, 0.06);
  }
  .svc-hero h1 { margin: 0; font-size: 2.5rem; font-weight: 700; letter-spacing: 0.05em; color: var(--on-brand) !important; }
  .svc-hero p { margin: 0.25rem 0 0; opacity: 0.88; font-size: 0.95rem; line-height: 1.5; color: #292524; }
  .svc-badge {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    background: rgba(28, 25, 23, 0.1);
    color: var(--on-brand);
    padding: 0.2rem 0.5rem;
    border-radius: 6px;
    margin-bottom: 0.6rem;
  }
  .stepper-wrap { margin: 1rem 0 1.5rem; }
  .stepper {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.35rem;
  }
  .step {
    flex: 1;
    text-align: center;
    font-size: 0.72rem;
    color: #64748b;
  }
  .step .dot {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    margin: 0 auto 0.35rem;
    line-height: 28px;
    font-weight: 700;
    font-size: 0.8rem;
    background: #e2e8f0;
    color: #475569;
  }
  .step.active .dot { background: var(--brand); color: var(--on-brand); border: 1px solid rgba(28,25,23,0.12); }
  .step.done .dot { background: var(--brand-soft); color: var(--brand-muted); border: 1px solid rgba(255, 203, 91, 0.5); }
  .step.active { color: var(--brand-muted); font-weight: 600; }
  .dish-card {
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    background: #fafafa;
    margin-bottom: 0.5rem;
    transition: border-color 0.15s ease;
  }
  .dish-card:hover { border-color: var(--brand); }
  .dish-card .num { color: var(--brand-muted); font-weight: 700; font-size: 0.85rem; }
  .dish-card .name { font-weight: 600; font-size: 1rem; margin-top: 0.15rem; color: var(--on-brand); }
  .recipe-sheet {
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 1.25rem 1.35rem;
    background: #fff;
    border-left: 4px solid var(--brand);
    margin-top: 0.5rem;
  }
  .footer-note {
    font-size: 0.8rem;
    color: #64748b;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid #e2e8f0;
  }
  .ing-cat-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--brand-muted);
    margin: 1rem 0 0.45rem 0;
    letter-spacing: -0.02em;
    padding-bottom: 0.15rem;
    border-bottom: 1px solid rgba(161, 98, 7, 0.2);
  }
  .ing-hint {
    font-size: 0.8rem;
    color: #57534e;
    line-height: 1.45;
    margin-bottom: 0.75rem;
  }
"""
        + _hero_emoji_css()
        + """
</style>
        """,
        unsafe_allow_html=True,
    )


def _hero_emoji_css() -> str:
    cycle = len(HERO_FOOD_EMOJIS) * HERO_EMOJI_SLOT_S
    return f"""
  @keyframes heroFoodEmojiSpin {{
    0% {{ opacity: 0; transform: scale(0.78) rotate(-14deg); }}
    6% {{ opacity: 1; transform: scale(1.12) rotate(0deg); }}
    16% {{ opacity: 1; transform: scale(1) rotate(0deg); }}
    24% {{ opacity: 0; transform: scale(0.84) rotate(12deg); }}
    100% {{ opacity: 0; transform: scale(0.84); }}
  }}
  .hero-emoji-cycle {{
    position: relative;
    display: inline-block;
    width: 1.35em;
    height: 1.12em;
    line-height: 1.12;
    vertical-align: -0.14em;
    margin-right: 0.12em;
  }}
  .svc-hero h1 .hero-emoji-cycle {{
    font-size: 1em;
  }}
  .hero-emoji-cycle span {{
    position: absolute;
    left: 0;
    top: 0.03em;
    opacity: 0;
    animation: heroFoodEmojiSpin {cycle:.4f}s cubic-bezier(0.45, 0, 0.55, 1) infinite;
    will-change: opacity, transform;
    filter: drop-shadow(0 1px 1px rgba(28, 25, 23, 0.12));
  }}
  @media (prefers-reduced-motion: reduce) {{
    .hero-emoji-cycle span {{
      animation: none;
    }}
    .hero-emoji-cycle span:not(:first-child) {{
      display: none !important;
    }}
    .hero-emoji-cycle span:first-child {{
      opacity: 1;
      position: relative;
      display: inline-block;
    }}
  }}
"""


def _render_stepper(phase: str) -> None:
    idx = _phase_step(phase)
    parts: list[str] = ['<div class="stepper-wrap"><div class="stepper">']
    for i, p in enumerate(PHASE_ORDER):
        cls = "step"
        if i < idx:
            cls += " done"
        elif i == idx:
            cls += " active"
        n = i + 1
        label = PHASE_LABELS[p]
        parts.append(
            f'<div class="{cls}"><div class="dot">{n}</div>{label}</div>'
        )
    parts.append("</div></div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def _default_state() -> MealSeedState:
    return {
        "session_id": str(uuid.uuid4()),
        "main_ingredient": "",
        "cuisine_category": "",
        "suggested_dishes": [],
        "chosen_dish": "",
        "retry_suggest_count": 0,
        "workflow_phase": "ingredient",
        "recipe_markdown": "",
        "messages_or_agent_state": None,
        "servings": 2,
    }


def _phase_step(phase: str) -> int:
    try:
        return PHASE_ORDER.index(phase)
    except ValueError:
        return 0


def _reset_session_ui() -> None:
    st.session_state.meal_seed = _default_state()
    for k in ("wf_ingredient", "ingredient_parts", "ing_manual_text"):
        if k in st.session_state:
            del st.session_state[k]


def _init_ingredient_parts_if_needed(ms: MealSeedState) -> list[str]:
    if "ingredient_parts" not in st.session_state:
        raw = (ms.get("main_ingredient") or "").strip()
        if raw:
            st.session_state["ingredient_parts"] = [
                x.strip() for x in re.split(r"[,，·/|]", raw) if x.strip()
            ]
        else:
            st.session_state["ingredient_parts"] = []
    return list(st.session_state["ingredient_parts"])


def _render_ingredient_picker(ms: MealSeedState) -> str | None:
    """재료 선택 UI. 확정 시 main_ingredient 문자열 반환, 아니면 None."""
    parts = _init_ingredient_parts_if_needed(ms)

    st.markdown(
        '<p class="ing-hint">아래 칩을 눌러 재료를 추가해주세요 '
        "아래에서 직접 입력해 추가할 수도 있어요.</p>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown("**지금 담긴 재료**")
        if not parts:
            st.caption("아직 없어요. 칩을 누르거나 직접 입력해 주세요.")
        else:
            for i, p in enumerate(parts):
                c1, c2 = st.columns([5, 1])
                with c1:
                    st.markdown(f"`{i + 1}.` **{html.escape(p)}**")
                with c2:
                    if st.button("삭제", key=f"ing_del_{i}", use_container_width=True):
                        st.session_state["ingredient_parts"] = [
                            x for j, x in enumerate(parts) if j != i
                        ]
                        st.rerun()
        if parts and st.button("전체 비우기", key="ing_clear_all"):
            st.session_state["ingredient_parts"] = []
            st.rerun()

    st.markdown("---")
    st.markdown("#### 👀 재료 골라담기")
    chips_per_row = 4
    for ci, (cat, items) in enumerate(INGREDIENT_BY_CATEGORY.items()):
        st.markdown(f'<p class="ing-cat-label">{html.escape(cat)}</p>', unsafe_allow_html=True)
        item_list = list(items)
        for row_start in range(0, len(item_list), chips_per_row):
            row_items = item_list[row_start : row_start + chips_per_row]
            cols = st.columns(len(row_items))
            for col, label in zip(cols, row_items):
                if col.button(
                    f"+ {label}",
                    key=f"ing_chip_{ci}_{row_start}_{label}",
                    use_container_width=True,
                ):
                    st.session_state.setdefault("ingredient_parts", []).append(label)
                    st.rerun()

    st.markdown("---")
    st.markdown("##### 직접 입력")
    st.caption("쉼표로 여러개 입력도 가능해요")
    manual = st.text_input(
        "직접 입력",
        key="ing_manual_text",
        placeholder="예: 청양고추, 남은 카레, 들깨가루",
        label_visibility="collapsed",
    )
    mcols = st.columns([1, 1, 2])
    with mcols[0]:
        if st.button("목록에 추가", use_container_width=True, key="ing_manual_add"):
            t = (manual or "").strip()
            if t:
                chunks = [x.strip() for x in re.split(r"[,，·/|]", t) if x.strip()]
                st.session_state.setdefault("ingredient_parts", []).extend(
                    chunks if len(chunks) > 1 else [t]
                )
                st.session_state["ing_manual_text"] = ""
                st.rerun()
    with mcols[1]:
        if st.button("입력칸 비우기", use_container_width=True, key="ing_manual_clear"):
            st.session_state["ing_manual_text"] = ""
            st.rerun()

    parts = st.session_state.get("ingredient_parts") or []
    joined = ", ".join(parts)
    if st.button("다음", type="primary", use_container_width=True, key="ing_next_step"):
        if joined.strip():
            return joined.strip()
        st.warning("재료를 하나 이상 추가해 주세요.")
    return None


def main() -> None:
    st.set_page_config(
        page_title=f"{SERVICE_NAME} — 오늘 뭐 해먹지",
        page_icon="🥘",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    _inject_app_css()

    if not os.getenv("OPENAI_API_KEY"):
        st.markdown(
            f'<div class="svc-hero"><div class="svc-badge">설정 필요</div>'
            f"<h1>{SERVICE_NAME}</h1><p>서비스를 켜려면 환경 변수 <code>OPENAI_API_KEY</code>를 설정해 주세요. "
            f"(프로젝트 루트 <code>.env</code> 권장)</p></div>",
            unsafe_allow_html=True,
        )
        return

    if "meal_seed" not in st.session_state:
        st.session_state.meal_seed = _default_state()

    ms: MealSeedState = st.session_state.meal_seed
    phase = ms.get("workflow_phase") or "ingredient"

    with st.sidebar:
        st.markdown(f"### {SERVICE_NAME}")
        st.caption(f"v{SERVICE_VERSION} · {SERVICE_LOCALE}")
        st.markdown(
            """
냉장고 속 재료와 오늘 끌리는 스타일을 바탕으로 메뉴 3가지를 제안하고,  
선택한 한 가지에 대해 **재료·조리 순서·팁**이 담긴 레시피를 생성해요.

**이럴 때 쓰세요**  
- 장보기 전 집에 있는 재료로 저녁 정하기  
- 같은 재료로 분위기만 바꿔 먹고 싶을 때  
- 요리 초보가 큰 그림만 잡고 싶을 때  

**알아두세요**  
- 대화·선택 내용은 **이 브라우저 세션**에만 남고, 서버에 계정 저장을 하지 않습니다.  
- 레시피는 **AI 생성 초안**입니다. 알레르기·조리 안전은 반드시 본인이 확인해 주세요.  
- 외부 레시피 검색 연동은 준비 중 입니다.
            """
        )
        st.divider()
        if st.button("다시 시작하기", use_container_width=True, type="secondary"):
            _reset_session_ui()
            st.rerun()

    st.markdown(
        f'<div class="svc-hero"><div class="svc-badge">{SERVICE_NAME} · Beta</div>'
        f"<h1>{_hero_h1_html()}</h1>"
        f"<p>{html.escape(SERVICE_TAGLINE)}</p></div>",
        unsafe_allow_html=True,
    )

    _render_stepper(phase)

    graph = build_meal_seed_graph()

    if phase == "ingredient":
        st.markdown("#### ① 오늘의 주재료")
        st.caption("집에 있는 재료를 많이 담을수록 메뉴 추천이 구체적으로 나와요.")
        picked = _render_ingredient_picker(ms)
        if picked is not None:
            ms["main_ingredient"] = picked
            ms["workflow_phase"] = "category"
            st.session_state.meal_seed = ms
            st.rerun()

    elif phase == "category":
        st.markdown("#### ② 어떤 스타일로 요리할까요?")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("선택한 재료", ms.get("main_ingredient") or "—")
        with c2:
            cat = st.selectbox("요리 스타일", CUISINES, index=0)
        if st.button("메뉴 3가지 추천 받기", type="primary", use_container_width=True):
            ms["cuisine_category"] = cat
            ms["event"] = "generate_suggestions"
            with st.spinner("셰프 에이전트가 메뉴를 고르고 있어요…"):
                out = graph.invoke(dict(ms))
            ms.update(out)
            ms["workflow_phase"] = "suggest"
            ms.pop("event", None)
            st.session_state.meal_seed = ms
            st.rerun()

    elif phase == "suggest":
        st.markdown("#### ③ 오늘의 후보")
        st.caption(f"{ms.get('main_ingredient')} · {ms.get('cuisine_category')} 조합으로 골랐어요.")
        dishes = ms.get("suggested_dishes") or []
        if not dishes:
            ms["event"] = "generate_suggestions"
            with st.spinner("메뉴 후보를 준비하는 중…"):
                out = graph.invoke(dict(ms))
            ms.update(out)
            ms.pop("event", None)
            st.session_state.meal_seed = ms
            st.rerun()
            return

        for i, d in enumerate(dishes, start=1):
            safe = html.escape(d)
            st.markdown(
                f'<div class="dish-card"><span class="num">후보 {i}</span>'
                f'<div class="name">{safe}</div></div>',
                unsafe_allow_html=True,
            )

        retry_used = (ms.get("retry_suggest_count") or 0) >= 1
        c1, c2 = st.columns(2)
        with c1:
            if st.button("다른 조합으로 다시 추천", disabled=retry_used, use_container_width=True):
                ms["retry_suggest_count"] = int(ms.get("retry_suggest_count") or 0) + 1
                ms["event"] = "generate_suggestions"
                with st.spinner("새 후보를 뽑는 중…"):
                    out = graph.invoke(dict(ms))
                ms.update(out)
                ms.pop("event", None)
                st.session_state.meal_seed = ms
                st.rerun()
        with c2:
            st.caption("재추천은 1회만 가능해요." if retry_used else "마음에 들지 않으면 한 번 더 뽑아 보세요.")

        choice = st.radio(
            "어떤 메뉴로 하시겠어요?",
            range(len(dishes)),
            format_func=lambda j: dishes[j],
            horizontal=False,
        )
        if st.button("이 메뉴로 확정", type="primary", use_container_width=True):
            ms["chosen_dish"] = dishes[int(choice)]
            ms["workflow_phase"] = "confirm"
            st.session_state.meal_seed = ms
            st.rerun()

    elif phase == "confirm":
        st.markdown("#### ④ 확인")
        dish = ms.get("chosen_dish") or ""
        st.markdown(f"**{html.escape(dish)}** 로 진행할까요?")
        ms["servings"] = int(
            st.number_input(
                "몇 인분으로 만들까요?",
                min_value=1,
                max_value=12,
                value=int(ms.get("servings") or 2),
                step=1,
            )
        )
        st.session_state.meal_seed = ms
        b1, b2 = st.columns(2)
        with b1:
            if st.button("네", type="primary", use_container_width=True):
                ms["event"] = "run_recipe"
                with st.spinner("셰프 AI가 레시피를 만들고 있어요✨ ..."):
                    out = graph.invoke(dict(ms))
                ms.update(out)
                ms.pop("event", None)
                st.session_state.meal_seed = ms
                st.rerun()
        with b2:
            if st.button("메뉴 다시 고르기", use_container_width=True):
                ms["workflow_phase"] = "suggest"
                st.session_state.meal_seed = ms
                st.rerun()

    elif phase == "done":
        dish = ms.get("chosen_dish") or ""
        st.success("레시피 카드가 준비됐어요!  아래 초안은 참고만 하고, 가열·식재료 안전은 꼭 확인해주세요!")
        st.markdown(f"### {html.escape(dish)}")
        with st.container(border=True):
            st.markdown(ms.get("recipe_markdown") or "_내용이 비어 있습니다._")
        if st.button("또 만들래요", type="primary", use_container_width=True):
            _reset_session_ui()
            st.rerun()

    st.markdown(
        '<p class="footer-note">오밥뭐는 OpenAI API를 사용합니다. 생성물의 정확성·안전성은 보장하지 않습니다. '
        "실제 배포 시 법적 문구·문의처·로그 정책을 추가하세요.</p>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

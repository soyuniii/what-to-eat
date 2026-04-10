"""
오늘 뭐 먹지? — LangGraph StateGraph(분기) + 레시피 단계 ReAct(create_react_agent) + Streamlit
실행: streamlit run streamlit_meal_planner.py
"""
from __future__ import annotations

import json
import os
import re
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv()


def _llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-5-mini")


# ----- Tools (ReAct + 직접 호출 겸용) -----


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


RECIPE_TOOLS = [draft_recipe, pantry_substitute_tip]

RECIPE_REACT_PROMPT = """당신은 주방 코치입니다. 반드시 도구를 사용하세요.
1) 먼저 `draft_recipe`로 본 레시피를 완성합니다.
2) 사용자가 대체 재료를 묻거나 재료가 애매하면 `pantry_substitute_tip`을 추가로 호출할 수 있습니다.
3) 마지막에 한국어로 짧게 격려 한 마디를 덧붙이세요."""


# ----- Structured LLM helpers -----


class IngredientOut(BaseModel):
    ingredient: str | None = Field(None, description="확정된 주재료 한글, 없으면 null")
    unclear: bool = Field(False, description="더 물어봐야 하면 true")
    reply: str = Field(..., description="사용자에게 보여줄 한국어 한두 문장")


class CuisineOut(BaseModel):
    cuisine: Literal["한식", "일식", "양식", "중식", "분식", "간편식/아무거나"] = Field(...)
    reply: str = Field(..., description="확인 멘트")


class PickOut(BaseModel):
    choice_index: int | None = Field(None, ge=1, le=3, description="1~3 번호")
    dish_name: str | None = Field(None, description="직접 친 메뉴명")
    unclear: bool = Field(False)
    reply: str = Field(...)


class ConfirmOut(BaseModel):
    confirmed: bool = Field(...)
    reply: str = Field(...)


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
    # fallback: first 3 non-empty lines
    return [ln[:40] for ln in lines[:3]] if lines else ["A", "B", "C"]


# ----- Graph state -----


class MealPlannerState(TypedDict, total=False):
    phase: str
    ingredient: str | None
    cuisine: str | None
    candidates: list[str]
    chosen_dish: str | None
    assistant_reply: str
    recipe_md: str | None
    invoke_react_recipe: bool
    user_input: str


def _node_process(state: MealPlannerState) -> MealPlannerState:
    text = (state.get("user_input") or "").strip()
    phase = state.get("phase") or "ingredient"
    llm = _llm()

    if phase == "ingredient":
        structured = llm.with_structured_output(IngredientOut)
        r = structured.invoke(
            f"""사용자: "{text}"
오늘 뭐 먹을지 상담 중. 주재료(예: 닭고기, 두부, 김치)를 정하려 함.
이미 주재료가 분명하면 ingredient에 짧게 적고 unclear=false.
애매하면 unclear=true로 질문 reply."""
        )
        if r.unclear or not r.ingredient:
            return {
                "phase": "ingredient",
                "assistant_reply": r.reply,
            }
        return {
            "phase": "cuisine",
            "ingredient": r.ingredient.strip(),
            "assistant_reply": f"{r.reply}\n\n어떤 스타일이 끌려요? **한식 / 일식 / 양식 / 중식 / 분식 / 간편식·아무거나** 중에서 골라 주세요.",
        }

    if phase == "cuisine":
        structured = llm.with_structured_output(CuisineOut)
        r = structured.invoke(
            f"""주재료 후보: {state.get("ingredient")}
사용자 입력: "{text}"
위 카테고리 중 하나로 매핑. 애매하면 간편식/아무거나."""
        )
        raw = suggest_dishes.invoke(
            {"main_ingredient": state.get("ingredient") or "", "cuisine_style": r.cuisine}
        )
        cands = _parse_three_dishes(raw)
        lines = "\n".join(f"{i + 1}) {n}" for i, n in enumerate(cands))
        return {
            "phase": "pick",
            "cuisine": r.cuisine,
            "candidates": cands,
            "assistant_reply": f"{r.reply}\n\n이런 메뉴는 어때요?\n{lines}\n\n**번호(1~3)** 또는 **메뉴 이름**을 알려주세요.",
        }

    if phase == "pick":
        cands = state.get("candidates") or []
        structured = llm.with_structured_output(PickOut)
        r = structured.invoke(
            f"""후보: {cands}
사용자: "{text}"
번호 1~3 또는 메뉴명으로 고름. 불명확하면 unclear=true."""
        )
        dish: str | None = None
        if not r.unclear:
            if r.choice_index and 1 <= r.choice_index <= len(cands):
                dish = cands[r.choice_index - 1]
            elif r.dish_name:
                dish = r.dish_name.strip()
        if not dish:
            return {
                "phase": "pick",
                "assistant_reply": r.reply or "1, 2, 3 중 하나나 메뉴 이름을 알려주세요.",
            }
        return {
            "phase": "confirm",
            "chosen_dish": dish,
            "assistant_reply": f"{dish}로 할까요? **네** / **아니요** 로 답해 주세요.\n\n{r.reply}",
        }

    if phase == "confirm":
        structured = llm.with_structured_output(ConfirmOut)
        r = structured.invoke(
            f"""선택된 요리: {state.get("chosen_dish")}
사용자: "{text}"
네/긍정이면 confirmed true, 다시 고르기/부정이면 false."""
        )
        if r.confirmed:
            return {
                "phase": "recipe",
                "assistant_reply": "좋아요! 레시피를 뽑고 있어요… 잠시만요.",
                "invoke_react_recipe": True,
            }
        return {
            "phase": "cuisine",
            "chosen_dish": None,
            "candidates": [],
            "assistant_reply": "알겠어요. 스타일을 다시 골라 볼까요? **한식 / 일식 / 양식 / 중식 / 분식 / 간편식·아무거나**",
        }

    if phase == "recipe":
        return state

    return {"assistant_reply": "알 수 없는 단계입니다. 새로 시작해 주세요.", "phase": "ingredient"}


def _route_after_process(state: MealPlannerState) -> str:
    if state.get("invoke_react_recipe"):
        return "recipe_react"
    return END


@st.cache_resource
def build_recipe_react_agent():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 없습니다.")
    return create_react_agent(_llm(), RECIPE_TOOLS, prompt=RECIPE_REACT_PROMPT)


def _node_recipe_react(state: MealPlannerState) -> MealPlannerState:
    agent = build_recipe_react_agent()
    dish = state.get("chosen_dish") or "요리"
    ing = state.get("ingredient") or ""
    cu = state.get("cuisine") or ""
    msg = (
        f"요리명: {dish}, 주재료: {ing}, 스타일: {cu}. "
        "반드시 draft_recipe 도구로 레시피를 작성하고, 필요하면 pantry_substitute_tip으로 팁을 추가해."
    )
    out = agent.invoke({"messages": [HumanMessage(content=msg)]})
    final = ""
    for m in out["messages"]:
        if m.type == "ai" and m.content:
            final = m.content
    recipe_body = final
    for m in reversed(out["messages"]):
        if m.type == "tool":
            if "draft_recipe" in (m.name or ""):
                recipe_body = m.content or recipe_body
                break
    return {
        "phase": "done",
        "recipe_md": recipe_body,
        "assistant_reply": f"### {dish}\n\n{recipe_body}",
        "invoke_react_recipe": False,
    }


def build_meal_graph():
    g = StateGraph(MealPlannerState)
    g.add_node("process", _node_process)
    g.add_node("recipe_react", _node_recipe_react)
    g.add_edge(START, "process")
    g.add_conditional_edges(
        "process",
        _route_after_process,
        {"recipe_react": "recipe_react", END: END},
    )
    g.add_edge("recipe_react", END)
    return g.compile()


# ----- Streamlit -----


PHASE_LABELS = [
    ("ingredient", "주재료"),
    ("cuisine", "카테고리"),
    ("pick", "메뉴 고르기"),
    ("confirm", "확인"),
    ("recipe", "레시피"),
    ("done", "완료"),
]


def _phase_index(phase: str) -> int:
    order = ["ingredient", "cuisine", "pick", "confirm", "recipe", "done"]
    try:
        return order.index(phase)
    except ValueError:
        return 0


def main() -> None:
    st.set_page_config(page_title="오늘 밥 뭐 먹지?", page_icon="🍚", layout="centered")

    if not os.getenv("OPENAI_API_KEY"):
        st.error("`.env`에 OPENAI_API_KEY를 설정하세요.")
        return

    st.title("🍚 오늘 밥 뭐 먹지?")
    st.caption("LangGraph 분기 + 레시피 단계는 ReAct 에이전트가 도구로 작성합니다.")

    if "meal_state" not in st.session_state:
        st.session_state.meal_state = {
            "phase": "ingredient",
            "ingredient": None,
            "cuisine": None,
            "candidates": [],
            "chosen_dish": None,
            "assistant_reply": "주재료로 쓰고 싶은 게 있나요? (예: **닭고기**, **두부**, **남은 김치**)",
            "recipe_md": None,
            "invoke_react_recipe": False,
        }
    if "chat_log" not in st.session_state:
        st.session_state.chat_log: list[tuple[str, str]] = []

    with st.sidebar:
        st.subheader("세션")
        if st.button("처음부터 다시"):
            st.session_state.meal_state = {
                "phase": "ingredient",
                "ingredient": None,
                "cuisine": None,
                "candidates": [],
                "chosen_dish": None,
                "assistant_reply": "주재료로 쓰고 싶은 게 있나요?",
                "recipe_md": None,
                "invoke_react_react": False,
            }
            st.session_state.chat_log = []
            st.rerun()
        st.markdown("**흐름**: 주재료 → 카테고리 → 추천 3선 → 확인 → ReAct 레시피")

    ms = st.session_state.meal_state
    idx = _phase_index(ms.get("phase", "ingredient"))
    st.progress(min((idx + 1) / 6, 1.0))
    st.caption(
        " · ".join(
            f"**{lab}**" if PHASE_LABELS[i][0] == ms.get("phase") else lab
            for i, (_, lab) in enumerate(PHASE_LABELS)
        )
    )

    for role, content in st.session_state.chat_log:
        with st.chat_message(role):
            st.markdown(content)

    if ms.get("assistant_reply") and (
        not st.session_state.chat_log
        or st.session_state.chat_log[-1][1] != ms["assistant_reply"]
    ):
        with st.chat_message("assistant"):
            st.markdown(ms["assistant_reply"])
        st.session_state.chat_log.append(("assistant", ms["assistant_reply"]))

    if prompt := st.chat_input("메시지를 입력하세요"):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_log.append(("user", prompt))

        ms["user_input"] = prompt
        graph = build_meal_graph()
        with st.spinner("생각 중…"):
            out = graph.invoke(ms)
        st.session_state.meal_state = {**ms, **out}
        # user_input 소비
        st.session_state.meal_state.pop("user_input", None)
        st.session_state.chat_log.append(
            ("assistant", st.session_state.meal_state.get("assistant_reply") or "")
        )
        st.rerun()


if __name__ == "__main__":
    main()

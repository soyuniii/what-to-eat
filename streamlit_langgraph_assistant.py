"""
미니 듀오링고 스타일 영어 학습 — LangGraph create_react_agent + Streamlit
실행: streamlit run streamlit_langgraph_assistant.py
"""
from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

load_dotenv()


def _coach_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-5-mini")


@tool
def build_vocabulary_drill(topic: str, level: str = "초급") -> str:
    """주제와 난이도(초급/중급/고급)에 맞는 영단어 8개 목록을 만듭니다. 각 항목: 영어 단어, 한국어 뜻, 짧은 영어 예문, 예문 한국어 해석. 단어 학습 단계에서 사용합니다."""
    llm = _coach_llm()
    prompt = f"""당신은 영어 교재 편집자입니다. 주제: "{topic}", 난이도: {level}.
다음 형식으로 정확히 8개 단어를 마크다운 표로 출력하세요 (열: Word | 뜻(한국어) | Example | 예문뜻).
일상·실전에서 쓰기 좋은 어휘로 고르세요. 다른 설명 없이 표만 출력하세요."""
    return (llm.invoke(prompt)).content or ""


@tool
def build_sentence_practice(topic: str, style: str = "혼합") -> str:
    """주제에 맞는 문장 연습 세트를 냅니다. style: 빈칸채우기 | 번역(한→영) | 혼합. 각 3문항, 정답은 마지막에 번호별로 제시. 문장 연습 단계에서 사용합니다."""
    llm = _coach_llm()
    prompt = f"""주제: "{topic}". 문장 연습 문제를 만드세요.
유형: {style} (빈칸채우기, 한국어를 영어로 번역하기를 섞어도 됩니다).
문항 3개. 각 문항에 번호, 문제, 힌트(한 줄). 마지막에 '— 정답 —' 아래에 번호별 모범 답안.
한국어 학습자를 위한 짧고 명확한 영어 문장을 사용하세요."""
    return (llm.invoke(prompt)).content or ""


@tool
def evaluate_speaking_attempt(reference_english: str, learner_text: str) -> str:
    """말하기(또는 따라 말하기) 연습: 모범 영어 문장(reference_english)과 학습자가 타이핑으로 적은 말(learner_text)을 비교해 격려, 어휘·어순·누락 피드백을 한국어로 짧게 제시합니다. 발음은 텍스트만으로 추정합니다."""
    llm = _coach_llm()
    prompt = f"""모범 문장: {reference_english}
학습자가 말한 내용(텍스트로 받은 전사): {learner_text}

한국어로 5문장 이내로: (1) 잘한 점 (2) 고칠 표현 (3) 모범 문장 다시 제시 (4) 다음 연습 팁."""
    return (llm.invoke(prompt)).content or ""


@tool
def suggest_speaking_line(topic: str, difficulty: str = "초급") -> str:
    """말하기 연습용으로 주제에 맞는 짧은 영어 문장 1개와 한국어 뜻, 그리고 연습 방법(천천히 읽기→타이핑으로 말하기)을 제시합니다."""
    llm = _coach_llm()
    prompt = f"""주제: "{topic}", 난이도: {difficulty}.
말하기 따라하기용 영어 문장 1개(15단어 이내), 한국어 해석, 연습 순서 2줄. 마크다운으로 간결하게."""
    return (llm.invoke(prompt)).content or ""


DUO_TOOLS = [
    build_vocabulary_drill,
    build_sentence_practice,
    evaluate_speaking_attempt,
    suggest_speaking_line,
]

DUO_SYSTEM_PROMPT = """당신은 한국인 학습자를 위한 '미니 듀오링고' 스타일 영어 코치입니다.

규칙:
- 항상 한국어로 안내하고 격려하되, 영어 예문·단어는 영어 그대로 보여주세요.
- 사용자가 단어 학습을 원하면 `build_vocabulary_drill`로 카드형 목록을 만들고, 외우기 팁을 덧붙이세요.
- 문장 연습이면 `build_sentence_practice`로 문제를 내고, 사용자 답을 받으면 짧게 채점·해설하세요.
- 말하기 연습이면 먼저 `suggest_speaking_line`으로 따라할 문장을 제시하고, 사용자가 타이핑으로 말한 내용이 오면 `evaluate_speaking_attempt`로 피드백하세요.
- 도구 호출 후 결과를 바탕으로 대화체로 정리해 주세요.
- 주제와 난이도는 사용자 메시지에 [주제: ...] [난이도: ...] 형태로 주어질 수 있습니다."""


@st.cache_resource
def build_agent():
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY가 설정되어 있지 않습니다. .env를 확인하세요.")
    llm = ChatOpenAI(model="gpt-5-mini")
    return create_react_agent(llm, DUO_TOOLS, prompt=DUO_SYSTEM_PROMPT)


class LangGraphConversation:
    """대화 히스토리를 유지하며 ReAct 그래프를 호출합니다."""

    def __init__(self, agent):
        self.agent = agent
        self.messages: list = []

    def chat(self, user_input: str) -> None:
        self.messages.append(HumanMessage(content=user_input))
        result = self.agent.invoke({"messages": self.messages})
        self.messages = list(result["messages"])

    def clear(self) -> None:
        self.messages = []


def render_lc_messages(messages: list) -> None:
    for msg in messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content or "")
        elif isinstance(msg, AIMessage):
            with st.chat_message("assistant"):
                if msg.content:
                    st.markdown(msg.content)
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        name = tc.get("name", "")
                        args = tc.get("args", {})
                        st.caption(f"도구: `{name}` {args}")
        elif isinstance(msg, ToolMessage):
            with st.chat_message("assistant"):
                st.caption("도구 결과")
                st.text((msg.content or "")[:2500])


def _ensure_conv(agent) -> LangGraphConversation:
    if "conv" not in st.session_state:
        st.session_state.conv = LangGraphConversation(agent)
    return st.session_state.conv


def main() -> None:
    st.set_page_config(
        page_title="미니 듀오링고 영어",
        page_icon="🦉",
        layout="wide",
    )

    try:
        agent = build_agent()
    except RuntimeError as e:
        st.error(str(e))
        return

    st.title("🦉 미니 듀오링고 · 영어 챕터")
    st.caption("한 주제를 정한 뒤 단어 → 문장 → 말하기 순서로 연습하세요. (LangGraph ReAct + gpt-5-mini)")

    if "topic" not in st.session_state:
        st.session_state.topic = ""
    if "level" not in st.session_state:
        st.session_state.level = "초급"
    if "chapter_active" not in st.session_state:
        st.session_state.chapter_active = False

    with st.sidebar:
        st.subheader("챕터 설정")
        topic_in = st.text_input(
            "학습 주제",
            value=st.session_state.topic or "카페에서 주문하기",
            placeholder="예: 여행 영어, 업무 이메일, K-pop 이야기",
        )
        level = st.selectbox("난이도", ["초급", "중급", "고급"], index=["초급", "중급", "고급"].index(st.session_state.level) if st.session_state.level in ["초급", "중급", "고급"] else 0)

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("챕터 시작", type="primary"):
                st.session_state.topic = topic_in.strip() or "일상 회화"
                st.session_state.level = level
                st.session_state.chapter_active = True
                st.session_state.conv = LangGraphConversation(agent)
                boot = (
                    f"[주제: {st.session_state.topic}] [난이도: {st.session_state.level}]\n"
                    "챕터를 시작했어요. 먼저 단어 학습 탭에서 할 일을 짧게 안내하고, "
                    "`build_vocabulary_drill`로 첫 단어 세트를 만들어 주세요."
                )
                with st.spinner("코치 준비 중…"):
                    st.session_state.conv.chat(boot)
                st.rerun()
        with col_b:
            if st.button("초기화"):
                st.session_state.conv = LangGraphConversation(agent)
                st.session_state.chapter_active = False
                st.rerun()

        st.divider()
        st.markdown(
            "**진행 순서**  \n1. 단어 학습  \n2. 문장 연습  \n3. 말하기 (타이핑으로 말한 내용 피드백)"
        )
        if st.session_state.chapter_active:
            st.success(f"주제: **{st.session_state.topic}** ({st.session_state.level})")

    if not st.session_state.chapter_active:
        st.info("왼쪽에서 주제를 입력하고 **챕터 시작**을 눌러 주세요.")
        return

    conv = _ensure_conv(agent)
    topic = st.session_state.topic
    level = st.session_state.level
    prefix = f"[주제: {topic}] [난이도: {level}]"

    st.subheader("대화 · 진행 상황")
    render_lc_messages(conv.messages)

    tab_words, tab_sents, tab_speak, tab_chat = st.tabs(
        ["📚 단어 학습", "✏️ 문장 연습", "🎤 말하기", "💬 자유 질문"]
    )

    with tab_words:
        st.markdown("단어 카드를 받고, 외운 뒤 코치에게 퀴즈를 요청해 보세요.")
        if p := st.chat_input("단어 학습 · 메시지", key="in_words"):
            with st.spinner("…"):
                conv.chat(f"{prefix} [모드: 단어 학습]\n{p}")
            st.rerun()

    with tab_sents:
        st.markdown("문제 풀이 후, 답을 입력하면 채점·해설을 받을 수 있어요.")
        if p := st.chat_input("문장 연습 · 메시지", key="in_sents"):
            with st.spinner("…"):
                conv.chat(f"{prefix} [모드: 문장 연습]\n{p}")
            st.rerun()

    with tab_speak:
        st.markdown(
            "코치가 영어 문장을 주면, **소리 내어 말한 뒤** 들린 대로 영어를 타이핑해 보세요. (텍스트 기반 피드백)"
        )
        if p := st.chat_input("말하기 · 메시지", key="in_speak"):
            with st.spinner("…"):
                conv.chat(f"{prefix} [모드: 말하기]\n{p}")
            st.rerun()

    with tab_chat:
        st.markdown("주제와 무관한 질문, 문법 질문 등.")
        if p := st.chat_input("자유 질문", key="in_chat"):
            with st.spinner("…"):
                conv.chat(f"{prefix} [모드: 자유]\n{p}")
            st.rerun()


if __name__ == "__main__":
    main()

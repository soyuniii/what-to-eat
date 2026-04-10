# what-to-eat

Streamlit + LangGraph 기반 **오늘 뭐 해먹지** 앱입니다.

**저장소:** [github.com/soyuniii/what-to-eat](https://github.com/soyuniii/what-to-eat)

## 요구 사항

- Python 3.11+ 권장
- OpenAI API 키 (`gpt-5-mini` 사용)

## 설치

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 환경 변수

`.env` 파일은 Git에 올라가지 않습니다 (`.gitignore`).

```bash
cp .env.example .env
# .env 안에 OPENAI_API_KEY= 뒤에 키를 입력
```

## 실행

```bash
streamlit run what_to_eat.py
```

## 포함 파일

| 파일 | 설명 |
|------|------|
| `what_to_eat.py` | 메인 앱 |
| `streamlit_meal_planner.py` | 참고용 예시 |
| `streamlit_langgraph_assistant.py` | 참고용 예시 |
| `seed.yaml` / `prd_report.html` | 요구사항·PRD |

from app.tools.sample_chatbot.router import _build_reply, chat
from app.tools.sample_chatbot.schema import ChatMessageRequest


def test_greeting_reply() -> None:
    result = chat(ChatMessageRequest(message="안녕하세요"))
    assert "안녕" in result.reply or "환영" in result.reply
    assert result.sessionId.startswith("sess-")


def test_question_reply() -> None:
    result = chat(ChatMessageRequest(sessionId="sess-fixed", message="사용 방법은?"))
    assert result.sessionId == "sess-fixed"
    assert len(result.reply) > 10
    assert "Backend" in result.reply or "README" in result.reply or "사용" in result.reply


def test_intro_prompt_reply() -> None:
    reply = _build_reply("서비스 소개해줘")
    assert "샘플" in reply or "Frontend" in reply or "3축" in reply


def test_support_prompt_reply() -> None:
    reply = _build_reply("지원 문의는 어떻게 하나요?")
    assert "FAQ" in reply or "문의" in reply or "지원" in reply or "상담" in reply


def test_general_reply_includes_message() -> None:
    reply = _build_reply("오늘 날씨 좋네요")
    assert "오늘 날씨 좋네요" in reply

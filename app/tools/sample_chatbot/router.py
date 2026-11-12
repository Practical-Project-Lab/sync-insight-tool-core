"""Sample Chatbot Core — 규칙·랜덤 기반 샘플 응답 (LLM 연동 전 단계)."""
from __future__ import annotations

import random
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter

from .schema import ChatMessageRequest, ChatMessageResponse

router = APIRouter(prefix="/tools/sample-chatbot", tags=["sample-chatbot"])

_GREETING_KEYWORDS = ("안녕", "hello", "hi", "반가")

_GREETING_REPLIES = (
    "안녕하세요! 챗봇 샘플 Core입니다. 궁금한 점을 이어서 말씀해 주세요.",
    "반갑습니다! Sample Chatbot 샘플에 오신 것을 환영합니다. 무엇이든 물어보세요.",
    "안녕하세요! 지금은 규칙 기반 샘플 응답 모드입니다. 아래 샘플 질문도 눌러 보세요.",
)

_INTRO_REPLIES = (
    "싱크인사이트 챗봇 샘플입니다. Frontend → Backend → Core 3축으로 메시지를 처리합니다.",
    "이 도구는 SR 제출용 스타터로, 말풍선 UI·세션 API·샘플 질문 패턴을 보여줍니다.",
    "Sample Chatbot은 대화형 도구 개발의 기본 골격을 담은 최소 구현 샘플입니다.",
)

_USAGE_REPLIES = (
    "사용 방법: Core(8010) → Backend(18082) → Frontend(5174) 순으로 기동한 뒤 채팅을 입력하세요.",
    "README의 3축 실행 가이드를 따라 Core·Backend·Frontend를 띄우면 바로 테스트할 수 있습니다.",
    "메시지를내면 Backend가 Core로 전달하고, 여기서 샘플 응답을 만들어 돌려줍니다.",
)

_SUPPORT_REPLIES = (
    "지원 문의는 운영 환경에서 티켓·이메일 채널로 연결합니다. 이 샘플에서는 안내 문구만 표시합니다.",
    "실제 서비스에서는 FAQ·상담원 연결 API를 Backend에 추가하면 됩니다.",
    "문의 접수 샘플 응답입니다. 플랫폼 병합 후 사내 지원 프로세스에 맞게 바꿔 주세요.",
)

_QUESTION_REPLIES = (
    "질문을 확인했습니다: 「{text}」 — 실제 도구에서는 RAG·LLM 파이프라인으로 답변을 생성합니다.",
    "「{text}」 에 대한 질문이군요. 운영 환경에서는 검색·LLM 호출 결과가 여기 채워집니다.",
    "좋은 질문입니다! 「{text}」 — 샘플 단계에서는 미리 준비된 규칙/랜덤 응답을 반환합니다.",
)

_GENERAL_REPLIES = (
    "말씀하신 내용을 받았습니다: 「{text}」",
    "네, 「{text}」 확인했습니다. 더 궁금한 점이 있으면 이어서 말씀해 주세요.",
    "「{text}」 — 샘플 챗봇이 응답했습니다. (실서비스에서는 LLM 답변이 표시됩니다)",
    "알겠습니다! 「{text}」 관련해서는 추후 RAG·LLM 연동 시 더 풍부한 답변이 제공됩니다.",
)


def _build_reply(message: str) -> str:
    text = message.strip()
    lower = text.lower()

    if any(k in lower for k in _GREETING_KEYWORDS):
        return random.choice(_GREETING_REPLIES)

    if any(k in lower for k in ("소개", "서비스", "뭐야", "무엇", "기능")):
        return random.choice(_INTRO_REPLIES)

    if any(k in lower for k in ("문의", "지원", "도움", "연락", "고객")):
        return random.choice(_SUPPORT_REPLIES)

    if any(k in lower for k in ("방법", "사용", "어떻게", "시작", "실행")):
        return random.choice(_USAGE_REPLIES)

    if "?" in text or "어떻게" in text or "방법" in text:
        return random.choice(_QUESTION_REPLIES).format(text=text)

    return random.choice(_GENERAL_REPLIES).format(text=text)


@router.post("/messages", response_model=ChatMessageResponse)
def chat(request: ChatMessageRequest) -> ChatMessageResponse:
    sid = request.sessionId.strip() if request.sessionId and request.sessionId.strip() else f"sess-{uuid.uuid4()}"
    return ChatMessageResponse(
        sessionId=sid,
        reply=_build_reply(request.message),
        processedAt=datetime.now(timezone.utc),
    )

"""Sample Chatbot Core — 로컬 단독 실행용 FastAPI 진입점."""
from fastapi import FastAPI

from app.tools.sample_chatbot.router import router as sample_chatbot_router

app = FastAPI(title="Sample Chatbot Core Sample")
app.include_router(sample_chatbot_router)

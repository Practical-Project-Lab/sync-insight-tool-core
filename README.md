# sync-insight-tool-core

싱크인사이트 외부 도구 개발 가이드(v1.0)에 맞춘 도구의 **Core 축**입니다. FastAPI로 챗봇 메시지를 처리하고, Backend만 이 API를 호출합니다.
`싱크인사이트_도구개발샘플.zip`의 챗봇 샘플 core에서 시작했습니다.

| 항목 | 내용 |
|------|------|
| toolCode | `SAMPLE_CHATBOT_TOOL` (manifest·API 명세는 Backend 저장소) |
| 기술 | Python 3.11 · FastAPI · Pydantic v2 · Poetry |
| 포트 | 8010 |
| Backend 저장소 | [Practical-Project-Lab/sync-insight-tool-backend](https://github.com/Practical-Project-Lab/sync-insight-tool-backend) (:18082) |
| 병합 위치 | `sync-insight-core/app/tools/sample_chatbot/` |

## 역할

- Backend에서 `POST /tools/sample-chatbot/messages` 로 호출
- 키워드·랜덤 기반 샘플 응답 생성 (LLM 연동 전 단계)
- `sessionId` 유지·발급

## main.py 등록 (플랫폼 병합 시)

```python
from app.tools.sample_chatbot.router import router as sample_chatbot_router

app.include_router(sample_chatbot_router)
```

## 로컬 실행

```bash
poetry install --extras dev
poetry run uvicorn app.main:app --reload --port 8010
```

- 정상 기동: `Uvicorn running on http://127.0.0.1:8010`
- Swagger: `http://localhost:8010/docs`

## 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| POST | `/tools/sample-chatbot/messages` | 메시지 처리 및 봇 응답 |

```json
{ "sessionId": "sess-optional", "message": "안녕하세요" }
```

```json
{ "sessionId": "sess-abc123", "reply": "안녕하세요! 챗봇 샘플 Core입니다. ...", "processedAt": "2026-06-08T09:00:00Z" }
```

## 샘플 응답 규칙

`app/tools/sample_chatbot/router.py` 의 `_build_reply()` 가 처리한다.

| 입력 유형 | 키워드 예시 | 동작 |
|-----------|-------------|------|
| 인사 | 안녕, hello, hi | 환영 메시지 풀에서 랜덤 |
| 서비스 소개 | 소개, 서비스, 기능 | 3축 구조 안내 중 랜덤 |
| 지원 문의 | 문의, 지원, 연락 | FAQ·상담 안내 중 랜덤 |
| 사용 방법 | 방법, 사용, 실행 | README·기동 순서 안내 중 랜덤 |
| 일반 | 그 외 | 에코 + 안내 문구 중 랜덤 |

## 테스트 (SR 제출 전)

```bash
poetry run pytest -q
```

## 자동 배포 (GitHub Actions → 오라클 서버)

```mermaid
flowchart LR
  A[push / PR] --> B[poetry install · pytest]
  B --> C{release 브랜치?}
  C -- 예 --> D[poetry.lock → requirements.txt<br>SSH로 전송]
  D --> E[deploy.sh: 새 venv 설치 · 재시작]
  E --> F{헬스체크}
  F -- 성공 --> G[배포 완료]
  F -- 실패 --> H[직전 릴리스로 롤백 · 워크플로 실패]
```

- 워크플로: [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml)
  - PR, `main` push: 테스트만 돈다.
  - `release` push, `release`에서 수동 실행(Actions → CI/CD → Run workflow → 브랜치 `release`): 통과하면 배포한다. `main`에서 검증한 뒤 `release`로 올리면 배포된다.
- 서버: `gradbot-micro-2` (오라클 도쿄, E2.1.Micro 1GB, Ubuntu 24.04). Backend도 같은 서버에 따로 배포된다.
- 서버 스크립트: [`deploy/deploy.sh`](deploy/deploy.sh)
  - 처음 실행하면 2GB 스왑(`/swapfile`), uv, Python 3.11(Ubuntu 기본은 3.12), `syncinsight` 서비스 계정, systemd 서비스를 설치한다. 다음부터는 이미 된 단계를 건너뛴다.
  - `/opt/sync-insight/core/releases/<시각>-<커밋>`에 새 venv를 만들고(`poetry.lock`에서 뽑은 해시 고정 `requirements.txt`, dev 제외) `/opt/sync-insight/core/current` 링크를 바꾼 뒤 재시작한다. 최근 릴리스 3개만 남긴다.
  - 헬스체크: `POST /tools/sample-chatbot/messages`가 `reply`를 돌려줘야 성공이다.
- Core는 서버의 `127.0.0.1:8010`에만 열린다. 외부에서 직접 부를 수 없다 (가이드 5.5: Frontend가 Core를 직접 호출하지 않는다).

### GitHub Secrets

| 이름 | 값 |
|------|------|
| `DEPLOY_HOST` | 서버 공용 IP |
| `DEPLOY_USER` | 배포에 쓰는 SSH 계정 (sudo 필요) |
| `DEPLOY_SSH_KEY` | 이 저장소 전용 배포 개인키 (팀원 키, Backend 저장소 키와 별도) |
| `DEPLOY_KNOWN_HOSTS` | 서버 호스트 키 (미리 확인한 값) |

배포 키는 서버 `authorized_keys`에 `restrict` 옵션(포워딩·pty 금지)으로 등록되어 있다. 유출되면 서버에서 `github-actions@Practical-Project-Lab/sync-insight-tool-core` 줄을 지우고 새 키로 Secret을 바꾼다.

### 서버에서 확인

```bash
systemctl status sync-insight-core
journalctl -u sync-insight-core -f             # Ctrl+C로 종료
ls -l /opt/sync-insight/core/current           # 현재 릴리스
```

비밀값·덮어쓸 환경 변수는 서버의 `/etc/sync-insight/core.env`에 적고 `sudo systemctl restart sync-insight-core`. 저장소에는 실값을 커밋하지 않는다.

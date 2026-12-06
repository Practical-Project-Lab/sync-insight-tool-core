# 프로젝트 작업 이력 — Core

Python 3.11 · FastAPI · Pydantic v2 · Poetry. 에피소드 검색, 결정 답변, 인수인계 문서 근거를 구성합니다. 싱크인사이트 샘플 ZIP의 `app/main.py`와 `app/tools/` 구조를 사용합니다. `app/tools/agentmem/`은 [agentmem `ea18cc8`](https://github.com/Practical-Project-Lab/agentmem/commit/ea18cc8694e6d269b9ecb8299af0e656f0688456)의 런타임 소스 스냅샷입니다. 원본 DB·세션·키는 포함하지 않습니다.

- `app/routers/memory.py`: FastAPI 어댑터. agentmem의 응답과 `/mcp` 계약을 유지합니다.
- `app/tools/agentmem/`: 원본 수집·검색·결정 엔진 및 `openapi.yaml`.
- 제출용 매니페스트와 외부 API 명세는 [Backend 저장소](https://github.com/Practical-Project-Lab/sync-insight-tool-backend)에 있습니다.

## 설치·실행

```bash
poetry env use 3.11
poetry install --extras dev
poetry run pytest -q
poetry run uvicorn app.main:app --host 127.0.0.1 --port 8010
```

기존 agentmem 저장소의 데이터가 있으면 Core 시작 전 읽기·쓰기 권한이 있는 별도 데이터 디렉터리에 준비합니다. 기존 작업 도중에 스키마 변경이 일어나지 않도록 원본은 그대로 두고 일관된 SQLite 복사본을 사용합니다. 새로 수집할 경우 별도의 `agentmem.toml`에서 데이터 위치와 `[[sources]]`, `[[projects]]`를 지정합니다.

```bash
poetry run python -m app.tools.agentmem -c /path/to/agentmem.toml update --only ingest,episodes --yes
AGENTMEM_CONFIG=/path/to/agentmem.toml poetry run uvicorn app.main:app --host 127.0.0.1 --port 8010
```

LLM 없이 적재하려면 TOML의 `[episodes]`에 `summaries = false`를 지정합니다. 새 프로젝트 저장소가 추가되면 Core를 재시작해 해당 저장소를 로드합니다. 데이터가 없는 경우 `/health`는 살아 있는 프로세스만 확인하며, 검색은 인덱스를 사용할 수 없다는 오류를 반환합니다.

| 환경변수 | 용도 |
|---|---|
| `AGENTMEM_CONFIG` | agentmem TOML 경로. 로컬 기본 `agentmem.toml` |
| `AGENTMEM_DATA_DIR` | Core에서 TOML의 `[data] dir`을 덮어씁니다. 배포 시 `/var/lib/sync-insight-agentmem` |
| `AGENTMEM_ENABLE_LLM` | `1`이면 분류·결정 답변용 LLM을 켭니다. 기본은 꺼짐 |
| `CORE_TOKEN_FILE` | Spring과 공유하는 내부 인증 토큰 파일. `/health` 외에는 토큰 없이는 조회할 수 없음 |
| `AGENTMEM_API_KEYS_FILE` | API 키 파일 경로. Core 실행 계정만 읽을 수 있게 관리하며 키를 한 줄에 하나씩 둡니다 |
| `AGENTMEM_FORCE_MODEL` | LLM 사용 시 모든 호출을 지정 모델로 고정합니다 (예: `claude-haiku-5-5`) |

서버에서 LLM을 사용하려면 별도 TOML의 `[llm]`에 `backend = "api"`를 지정하고 키를 준비하세요. LLM을 켠 뒤에는 해당 요청의 텍스트와 근거 데이터가 설정한 LLM 제공자에 전송될 수 있습니다. 로컬 조회는 BM25를 사용하며 dense 모델은 설치하지 않습니다.

## 배포

PR·`main`은 테스트만, `release`는 테스트 후 배포합니다. 서버에서 Core는 전용 서비스 계정으로 `127.0.0.1:810`에만 열립니다. 1024 미만 포트라 Core가 재시작하는 동안에도 일반 계정이 그 포트를 먼저 열어 Spring의 내부 토큰을 받을 수 없습니다. Core 배포가 내부 토큰을 만들고 systemd가 두 서비스에만 읽기 전용으로 전달합니다. 설정은 `/etc/sync-insight/core.env`, 데이터는 릴리스 밖의 전용 상태 디렉터리에 둡니다. 브라우저는 Spring을 통해서만 접근합니다.

Pi 플러그인은 기존 개인 환경의 agentmem 연결을 그대로 사용합니다. 개인 PC에서 비민감 시연 데이터로만 Core에 직접 연결할 때는 `CORE_TOKEN_FILE`을 설정하지 않고 `AGENTMEM_UNAUTHENTICATED_DEMO=1`로 Core를 실행한 뒤 `run.py --memory-url http://127.0.0.1:8010 --memory-scope <프로젝트>`를 사용할 수 있습니다. 공유 서버에는 이 모드를 사용하지 않습니다.

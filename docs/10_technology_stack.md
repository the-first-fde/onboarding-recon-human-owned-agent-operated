# 10. 기술 스택 · 기존 구조 조사 (E9-02)

v2 의 기본 스택과 고정 버전, 그리고 v1(main `a1e64fa`)에서 무엇을 그대로 쓰고 무엇을 고치고 무엇을 빼는지 적는다. 결정 이유는 ADR, 측정 전 기술은 `11_experiments.md`.

## 1. 기존 구조 조사 (main `a1e64fa`)

| 영역 | 지금 있는 것 | 계약 · 경계 | v2 |
|---|---|---|---|
| 판정 엔진 | `src/recon` 결정론 모듈: `deadlines` · `evidence` · `judge` · `pipeline` (상태), `freshness` · `proposals` · `reflection` (최신화) | ADR-004 · 007, 02 · 07 | **재사용**. 그래프 노드가 그대로 부른다 (ADR-011) |
| 입력 계약 | `models.Event` · `KINDS` · `Case`, 증거 규칙 YAML, `rules/derived_docs.yaml` | 08 2 · 3절, agent_authoring 2절 | **재사용**. 새 kind 를 만들지 않는다 |
| 출력 계약 | `output.py` `StatusFile` · `FreshnessFile` · `RunSummary` 등, `schemas/` 생성물 `schema_version 1.0` | 07, CLAUDE.md 절대 규칙 8 | **재사용**. API · 그래프 · 화면이 같은 모델. 새로 더하는 것: 실행 상태 · 검토 요청/응답 모델, `Decision` 값 확장 (E13-01 · 04 · 06), ON-57 확장 (REQ-15, ADR 필요) — 모두 07 · schemas · 샘플과 같은 PR |
| KMS · 검색 | `data/knowledge` Markdown + YAML, `knowledge.py` 로더, `retriever.py` 메타데이터 · 키워드 검색, `context.py` | ADR-007, 08 6절 | **개선**. 파일이 원본, DB 는 색인 · 판 이력 (ADR-010). 파일 경로는 남김 |
| LLM | `mapper.py` (등급 B 매핑) · `drafter.py` (초안), 파일 응답 저장소, 선택형 `llm_langchain.py` | `MappingResult` 검증, 05 4절 캐시 | **재사용** + 그래프 LLM 노드로 감쌈 |
| Notion 읽기 | `notion.py` · `notion_live.py` · `notion_normalize.py`, 허용 목록, 읽기 전용 | ADR-006, 04 2절, 08 6절 | **재사용**. 쓰기 경로는 만들지 않는다 |
| API | FastAPI 루프백(`api.py` · `api_engine.py`), 판정기 `pipeline` · `baseline`, 메모리 캐시 | ADR-008 | **개선**. 실행 · 조회 · 검토 API 추가 (E13-06), 기존 GET 은 부작용 0 유지 |
| 화면 | Streamlit `ui/` (API · 파일 모드) | ADR-005 · 008, CLAUDE.md 9 | **교체 예정**. React (ADR-009). 이전 확인(E14-05)까지 유지 |
| 추적 | 선택형 LangSmith (`tracing.py`) | 04 S3 · S10 | **개선**. 안전 trace · 비용 · 지연 (E15-03) |
| 평가 | `eval/replay.py` · `score.py` · `freshness_score.py`, `run.json limits` | 05 | **재사용**. v2 기준선 05 7절 |
| 하네스 | 경로 가드 훅 · pre-commit · `pii_scan.py` · 계약 테스트 · 스킬 | conventions/development_principles.md 4절 | **재사용** |
| 테스트 | `tests/` 테스트 파일 64개, 3548 통과 (a1e64fa, docs/05 7절 · E15-01 에서 추가) | — | **재사용** + DB · 그래프 · API · E2E 추가 (E15-04 · 05) |

### 기존 결정과의 관계

| ADR | v2 에서 |
|---|---|
| ADR-001 온보딩 먼저 | 그대로 |
| ADR-002 승인 후 반영 | 그대로. 검토는 HITL 로 화면에서 하지만 원래 체크리스트 쓰기는 여전히 승인 경로로만 |
| ADR-003 서버 없음 | ADR-008 이 화면 부분을 이미 바꿈. v2 는 같은 원칙(루프백 · 배포 없음)으로 DB 컨테이너 하나를 더함 (ADR-010 「바꾸는 결정」) |
| ADR-004 판정은 코드 | 그대로. 그래프 분기도 코드 값으로만 (ADR-011) |
| ADR-005 로컬 뷰어 | 결정 3 · 5 를 ADR-009 가 바꿈. 로컬 · 판정하지 않음은 그대로 |
| ADR-006 원본에 쓰지 않음 | 그대로. 결정 6 「화면은 읽기만」은 ADR-009 결정 3 범위(검토 결정 · 실행 요청 · 승인된 업무 설정 변경)로 바뀜. 모두 전용 저장소에만 쓰고 노션 원본에는 쓰지 않음 |
| ADR-007 RAG 는 찾고 판정은 코드 | 그대로. 검색만 pgvector 로 넓힘 |
| ADR-008 로컬 REST API | 결정 7 「별도 DB 없음」을 ADR-010 이 바꿈. 결정 6 「LLM 새로 부르지 않음」은 평가 모드에서 그대로, 운영 모드는 사람 승인 · 호출 상한 아래 실호출 허용 (ADR-011 결정 9). 「인증 토큰 없음」은 ADR-009 결정 8 이 바꿈. 쓰기 API 방어는 ADR-009 결정 4 |

v1 이력(BACKLOG E0 ~ E8)과 병합 PR 은 그대로 두고, v2 이슈가 재사용 대상을 위 표로 가리킨다.

## 2. 기본 스택 (고정 버전, 2026-12-07 조사)

버전은 조사일 최신 안정판 기준이다. 실제 고정(`pyproject.toml` · `package-lock.json` · compose 이미지 태그)은 각 이슈가 도입할 때 같은 값으로 하고, 다르게 고정하면 이 표를 같은 PR 에서 고친다.

| 층 | 선택 | 버전 | 도입 이슈 | 결정 |
|---|---|---|---|---|
| 언어 | Python | 3.12 이상 (기준 환경 3.12.4, CI 3.12) | 기존 · E15-08 | — |
| 도메인 계약 | Pydantic · PyYAML | 2.14.4 · 6.0.4 | 기존 | ADR-004 |
| API | FastAPI · uvicorn | 0.165.1 · 0.55.0 | 기존 | ADR-008 |
| DB | PostgreSQL + pgvector (Docker 이미지 `pgvector/pgvector:0.8.7-pg18-trixie`, 루트 `compose.yaml`. CI coverage job 도 같은 compose 파일로 띄운다) | PostgreSQL 18 · pgvector 0.8.7 | E11-01 #14 (도입됨, 실행 · 복구는 `12_local_db.md`) | ADR-010 |
| DB 접근 | SQLAlchemy · Alembic · psycopg(3, `psycopg[binary]`) · pgvector(Python) — 선택 설치 그룹 `db` | 2.1.10 · 1.20.1 · 3.3.9 · 0.5.1 | E11-01 (설치 · 연결 기반) · 02 (Alembic 골격 · 스키마) | ADR-010 |
| 워크플로 | LangGraph · langgraph-checkpoint-postgres (+ psycopg-pool 3.2 이상, 체크포인터 의존) — 선택 설치 그룹 `workflow` (E13-01 은 `langgraph` 만. 전이 의존 langgraph-checkpoint 4.3.2 · langgraph-prebuilt 1.1.3 · langgraph-sdk 0.4.16 · ormsgpack 1.13.1 · meteorjson 3.13.0, 2026-12-11 설치 확인) | 1.2.25 · 3.2.1 | E13-01 · 02 (도입됨. 체크포인터 추가 설치는 `langgraph-checkpoint-postgres` · `psycopg-pool` 3.3.4 두 개, 기존 고정판 불변 — 2026-12-11 기존 `.venv` 와 깨끗한 venv 에서 확인) | ADR-011 |
| LLM | anthropic · langchain-anthropic (선택) | 2.14.0 · 1.7.13 | 기존 | ADR-004 · 007 |
| 추적 | LangSmith (선택) | 0.16.5 | 기존 · E15-03 | — |
| Notion 읽기 | claude-agent-sdk (선택) | 0.2.189 | 기존 | ADR-006 |
| 화면 | React · TypeScript · Vite · Tailwind CSS (`@tailwindcss/vite`) | 19.3.1 · 7.0.2 · 8.4.1 · 4.3.5 (TypeScript 7 은 생성기 · 린터 호환을 E14-01 에서 확인, 안 맞으면 5 계열) | E14-01 #16 | ADR-009 |
| 화면 데이터 | @tanstack/react-query | 5.108.6 | E14-02 | ADR-009 |
| Node | Node.js LTS | 22.12 이상 (Vite 8 요구), 기준 환경 22.23.1 | E14-01 | ADR-009 |
| 기존 화면 | Streamlit | 1.68.0 | 기존 (E14-05 까지) | ADR-005 |

호환 확인: LangGraph 1.2.25 는 `langchain-core >=1.4.7,<2` 를 요구하고 지금 환경(1.8.5)과 맞는다. 체크포인터는 `psycopg >=3.2` 로 위 psycopg 3.3.9 와 맞는다. SQLAlchemy 2.1 은 PyPI 표기상 Python 3.11 이상을 요구하고(2026-12-07 조회) `requires-python >=3.12` 를 만족한다.

## 3. 넣지 않는 것

| 하지 않는다 | 이유 |
|---|---|
| 별도 벡터 DB · Redis · 메시지 브로커 | PostgreSQL 하나로 색인 · 큐 · 체크포인트를 함께 둔다 (ADR-010) |
| 멀티테넌시 · 사용자 관리 서버 | 한 조직 · 로컬 실행. 역할(HR 운영자 · 승인된 리더)은 서버 인가로 강제하지만(ADR-009 결정 8), SaaS 멀티테넌시와 별도 사용자 관리 서버는 두지 않는다. 인증 방식은 E11-05 #27 · E13-06 #31 전 새 ADR |
| 별도 서비스 분리 · 컨테이너 오케스트레이션 | 프로세스는 API · 워커 · DB 셋, 로컬 compose 로 충분 |
| 외부 배포 · 관리형 DB | docs/04 S8, 인터뷰 제약 |
| `langchain-postgres` 등 벡터스토어 래퍼 | 판 · 권한 필터를 SQL 에서 직접 통제 (ADR-010 결정 3) |
| 멀티 에이전트 · 자율 실행 | 재현성 · ADR-004 (ADR-011 결정 7) |
| OKF 별도 도입 | LLM Wiki 원칙을 기존 KMS 에 적용하고 OKF 는 보류 (EXP-06) |

측정 전에는 위 목록 밖 기술도 들이지 않는다. 후보는 `11_experiments.md` 에 가설과 채택 기준을 적고, 측정해 기준을 넘을 때 ADR 로 들인다.

## 4. 운영 · 보안 경계 (v2 에서도 그대로)

- 모든 서비스는 루프백 · 로컬 Docker 에서만 연다. 외부 주소 바인딩을 하지 않는다.
- DB · 색인 · 체크포인트에 허용 목록 밖 속성과 데이터팩 원본을 넣지 않는다. DB 볼륨 · `.env` 는 커밋하지 않는다.
- 임베딩 공급자에 보내는 텍스트 규칙은 E11-03 착수 전에 docs/04 에 더하고 사람 승인을 받는다 (ADR-010 결정 5). 그 전에는 외부 임베딩 호출을 하지 않는다.
- 세 OS 에서 같은 명령으로 돈다 (D11 · D12).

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
| 추적 | 선택형 LangSmith (`tracing.py`, 워크플로 계측 `workflow/observe.py`) | 04 S3 · S10 · 1-3 | **개선됨** (E15-03 #20). 허용 목록 trace · 노드별 지연 · 시도 · 캐시 · 공급자 요청 · 토큰 · 비용 상태. 5절 |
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

## 5. 실행 관측 (E15-03 #20, REQ-19)

책임 분리: LangGraph 는 실행 · 상태 전이, PostgreSQL 은 등록 · 영속 상태 · 재개 · 감사, LangSmith 는 실행 관측과 성능 · 비용 분석, 평가 엔진(docs/05)은 정확성 · 회귀 · 업무 효과를 맡는다. LangSmith 의 값은 업무 판정 · 권한 · 실행 완료 · 재개 가능성의 근거로 쓰지 않는다. 외부 전송 보안 계약은 docs/04 1-3.

### 5-1. 켜기 · 끄기

| 경로 | 켜는 방법 | 관측 |
|---|---|---|
| `run_signal` · `start_run` · `resume_run` | `tracer=make_tracer("langsmith", profile=WORKFLOW_PROFILE)` 를 넘기고 `LANGSMITH_API_KEY` 설정 | 시도마다 루트 `run` + 실제로 실행한 노드 span, 재개는 `rehydrate` span 추가 |
| `scripts/run_notion_freshness.py` (v1) | `--trace langsmith` + 키 | 루트 `run` + `freshness` (기존 계약, 루트에 토큰 · usage 상태 3칸 추가) |
| `get_run_status` | — | 관측하지 않는다(조회 · 폴링은 실행 · 모델 호출로 세지 않음) |

- tracer 는 **실행 시도 하나**에 묶인다. 같은 tracer 를 다시 넘기면(순차 · 동시 모두) 그 실행은 관측하지 않고 넘겨받은 tracer 를 기록 · 종료하지 않는다. 진입 함수는 정상 · 조기 종료 · 거부 · 예외 모든 경로에서 자기가 묶은 tracer 를 닫는다.
- tracer 는 한 실행 · 한 스레드 소유를 전제한다(지금 그래프는 선형 · 동기). 병렬 노드를 넣으면 다시 검토한다.
- 전송은 진입 함수 끝에서 DB 연결을 닫은 뒤(실행 advisory lock · 트랜잭션 밖) 동기로 한다. 큐 · 배경 worker 를 두지 않는다.

### 5-2. 지표 정의

| 지표 | 칸 (span) | 단위 · 출처 | 의미 · 한계 |
|---|---|---|---|
| 실행 경과 시간 | `elapsed_ms` (루트) | ms, `perf_counter` | 그 실행 **시도**의 활성 처리 시간. 재개의 문맥 재구성 포함, 외부 전송 시간 제외. 시도 사이의 중단 · 대기 시간은 측정하지 않는다. 재개 전후 합은 활성 처리 합이다 |
| 노드 실행 시간 | `elapsed_ms` (노드) | ms, `perf_counter` | 노드 handler 만. 단계 digest 기록 · 체크포인트 쓰기는 루트에만 들어간다. 그래서 digest · 체크포인트 쓰기에서 실패한 노드도 노드 span 은 `ok` 로 남을 수 있다 |
| 문맥 재구성 | `rehydrate` span `elapsed_ms` · `nodes_rehydrated` | ms · 개 | 재개 때 완료 노드 결과를 다시 만든 시간과 노드 수. 노드 수는 재구성이 끝까지 성공했을 때만 확정하고, 도중에 실패하면 `null`(미확정)이다 — 처리량 0 과 구분하며 부분 재구성 수는 세지 않는다. 재구성 중 캐시 접근은 `rehydrate` span 에만 잡히고 노드 span · `nodes_executed` 와 겹치지 않는다 |
| 노드 실행 횟수 | `nodes_executed` (루트) · 노드 span 수 | 회 | 이번 시도에서 실제로 실행한 노드만 |
| 모델 completion 시도 | `completion_attempts` | 회, `CountingClient` | 모델 입력 관문을 통과한 요청 시도. 관문 차단은 노드 사유 `model_input_blocked` 로 보인다 |
| 캐시 적중 · 미적중 | `cache_hits` · `cache_misses` | 회, `CachedClient` 판정 지점 | 저장 응답이 메타데이터 · 형식 검증을 통과해 반환되면 적중, 없거나 검증에 실패하면 미적중 |
| 실제 공급자 요청 | `provider_requests` | 회, `AnthropicDraftClient.request_observer` | SDK 요청 시도(실패 포함). 캐시 적중 · 미적중은 요청이 아니다. 평가 모드는 구조적으로 0 |
| 입력 · 출력 토큰 | `input_tokens` · `output_tokens` (루트) | token, 공급자 `usage` | 이번 시도의 실호출에서 보고된 합. 보고가 없으면 `null`. 저장 응답의 과거 사용량은 알 수 없어 채우지 않는다 |
| usage 상태 | `usage_status` | 열거 | `no_provider_requests`(요청 0) · `reported`(모든 요청 보고) · `partial`(일부만, 실패 요청 포함) · `not_reported` · `invalid`(공급자 값 형식 오류, `reported` 보다 우선) |
| 비용 상태 | `cost_status` | 열거 | `no_provider_requests`(요청 0 → 이번 시도 신규 비용 0 확정) · `not_measured`(요청이 있었으나 단가표가 없어 계산하지 않음) · `unknown`(요청 수를 확정할 수 없음 — 카운터 장애는 trace 를 보내지 않으므로 실제로는 전송되지 않는다). 금액 칸 · 단가표 · 실제 청구 비용은 없다(운영 실호출 예산 #23 에서 다시 정한다) |
| 결과 코드 | `reason` · `lifecycle` · `analysis` · 노드 `status` | 고정 코드 | 공개 결과(`RunStatusView` · `ResumeOutcome`) · 단계 결과와 같은 집합. 거부(`RunRefused`)는 거부 코드만, 진입 입력 검증 실패는 `failed` · `invalid_input`, 그 밖에 그대로 전파된 예외는 세 칸 모두 `null`(결과 미확정, DB 의 `running` 과 어긋나지 않게) |
| 재개 · 재실행 | `entry` · `execution_epoch` · `correlation_ref` | — | 같은 run 의 시작 · 재개 시도는 같은 상관 ID, 다른 trace ID. 죽은 프로세스의 시도는 메모리에 있던 기록이 전송되지 않는다(업무 재시도 사유가 아님) |
| 잘림 | `truncated` (루트) | bool | span 상한(16) 초과 시 기록을 멈춘 표시 |

LangGraph 제어 흐름 예외(interrupt 계열)는 노드 실패로 기록하지 않는다.

**오류 칸 (`error`).** LangSmith 레코드의 최상위 `error` 는 업무 lifecycle 이 아니라 그 **실행 시도의 결과**다. 값은 결과 코드 허용 목록 안의 고정 코드만 쓰고 예외 원문은 넣지 않는다. LangSmith 기본 오류 필터 · 오류율은 아래 표에서 루트 `error` 가 채워지는 행(확정 실패 · 노드 예외 전파 · 확인된 DB 장애)을 센다.

| 경우 | 루트 `error` | 노드 `error` | 루트 출력 `lifecycle` · `reason` |
|---|---|---|---|
| 정상 종료 · 업무상 조기 종료(`completed`, 캐시 미적중 `not_measured` 포함) | `null` | `null` | 확정 값 |
| 확정 실패(`lifecycle=failed`, 노드 step `failed` · `checkpoint_write_refused` 등) | 최종 `reason` | 실패한 노드만 그 step `reason` | `failed` · 사유 |
| 노드 예외 전파(DB lifecycle 은 `running` 그대로) | `node_failed` | 그 노드 `node_failed` | `null` · `null` |
| 확인된 DB 장애(`start_run` · `resume_run` 이 `db_unavailable` 로 바꾼 경우, DB lifecycle 은 그대로) | `db_unavailable` | `null` | `null` · `db_unavailable` |
| 정책 거부 · 권한 거부 · `run_busy` · 재개 거부 · interrupt · `resumed` | `null` | `null` | 거부 코드 또는 확정 값 |
| 그 밖의 노드 밖 예외(허용 코드로 바뀌지 않고 전파된 예외) | `null` | `null` | `null` · `null` |

확인된 DB 장애는 기존 허용 코드 `db_unavailable` 을 그대로 `error` 에 쓴다. 업무 lifecycle · 예외 · 재개 계약은 바꾸지 않는다. 허용 코드로 바뀌지 않고 전파된 노드 밖 예외는 맞는 코드가 없어 `error` 를 채우지 않는다. 이 경우는 「루트 `error` 가 `null` 이고 출력 `lifecycle` 과 `reason` 이 모두 `null`」로 조회한다(결과 미확정 시도). 새 오류 코드는 만들지 않았다.

### 5-3. 전송 시간 · 자원 한도

- 요청별 timeout: 연결 · 읽기 각 1초, 재시도 0.
- 전체 전송 예산: 3초. 각 요청 직전에 남은 예산을 확인하고, 첫 실패 또는 예산 소진에서 남은 레코드를 보내지 않는다.
- 잔여 위험: SDK 는 진행 중인 요청을 예산 시점에 끊지 못한다. 실제 상한은 「예산 + 요청 1건의 소켓 timeout」이고, 응답 헤더를 느리게 흘리는 서버 · DNS 지연은 소켓 timeout 단위로만 끊긴다. 전송은 호출자 스레드에서 동기로 일어나 API 응답을 그만큼 늦출 수 있다. 목적지가 고정이라 위험은 낮다. 배경 전송이 필요하면 #23 · #31 에서 정한다.
- span 의 시작 · 끝 시각(벽시계, UTC)은 tracer 안에서 엄격히 증가하도록 발급한다(같거나 되돌아간 값은 직전 값 + 1µs). 그래서 시계 해상도가 거친 환경(Windows)이나 시계 역행에서도 형제 순서 · 부모 포함 관계가 실행 순서대로 유지된다. 이 보정은 순서 표시용이고, 지연 값은 `perf_counter` 기반 `elapsed_ms` 를 쓴다.

### 5-4. 관측 오버헤드 (측정)

재현: `PYTHONPATH=$PWD/src:$PWD python -m eval.workflow_trace_overhead --repetitions 100` (합성 입력만, 실제 LangSmith · 모델 호출 없음). `run_signal` 합성 경로에서 6개 노드를 모두 실행하고, 모드마다 워밍업 5회 뒤 실행 순서를 정순 · 역순으로 교대하며 짝지어 잰다. 시간 범위는 tracer 생성부터 동기 전송 · 종료까지다.

환경 (2026-12-14): macOS 26.7.1 x86_64, Intel Core i9-9880H(논리 16), Python 3.12.4, langsmith 0.16.5 · langgraph 1.2.25. 반복 100회.

| 모드 | 실행 중앙값 / p95 (ms) | 관측 끔 대비 추가 중앙값 / p95 (ms) |
|---|---|---|
| 관측 끔 | 26.56 / 30.34 | — |
| 가짜 수신기 (로컬 계측만, 네트워크 없음) | 30.65 / 34.57 | 4.30 / 7.54 |
| 루프백 HTTP 서버 (실제 SDK 직렬화 · 전송 포함) | 39.32 / 46.10 | 12.95 / 18.62 |

- 로컬 계측 비용의 대부분은 전송 전 보조 개인정보 검사다(중앙값 3.03 ms). 허용 모델 검증 0.41 ms, span 생성 0.28 ms. 실행 크기와 무관한 고정비라, 실제 실행 시간이 길수록 비율이 줄어든다.
- 루프백 값과 가짜 수신기 값의 차이(약 8.7 ms)가 레코드 7건(루트 1 + 노드 6)의 SDK 직렬화 · HTTP 왕복 비용이다. 실제 LangSmith 의 네트워크 지연은 측정하지 않았다(외부 전송 미승인).
- 한계: `start_run` · `resume_run` · PG 경로는 측정하지 않았다. 「관측 끔」 기준은 변경 전 코드가 아니라 래퍼가 있는 현재 코드다.

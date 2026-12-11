# 01. 아키텍처 — 파이프라인과 코드/LLM 분담

> **v2 상태: 유효** — v1 에서 이어받아 v2 에서도 지키는 문서다. v1 출처: [v1 `a1e64fa` 판](https://github.com/the-first-fde/hr-recon-agent/blob/a1e64fa/docs/01_architecture.md). 이 문서의 이슈 · PR 번호(#N)와 「BACKLOG Exx」는 v1 레포 기준이다.
>
> 일부 대체: 화면(로컬 뷰어, ADR-005 결정 5)은 ADR-009, 「서버 없음 · 별도 DB 없음」은 ADR-008 · ADR-010 이 바꾼다. 실행 진입점은 ADR-011 이 하나 더한다(기존 `pipeline.run` 은 그대로. 공지 한 건 단위 그래프 `recon.workflow`, E13-01 확정 노드 순서는 ADR-011 「E13-01 확정」). 파이프라인 ①~⑥ 과 코드/LLM 분담(판정은 코드)은 그대로다. LLM 실호출은 평가 모드에서 그대로 막고, 운영 모드에서만 사람 승인 · 호출 상한 아래 허용한다 (ADR-011 결정 9).

## 1. 한눈에

```mermaid
flowchart TD
  T["예약 실행<br/>매일 18:00 KST"] --> S1
  S1["① 케이스 목록<br/>입사자 DB에서 진행 중인 사람"] --> S2
  S2["② 기한 계산<br/>D-n · 확정+n · 주말→앞 평일 · 조건"] --> S3
  RULES[(rules/evidence_rules.yaml)] --> S3
  S3["③ 증거 수집<br/>규칙대로 채널 조회"] --> S4
  S3 -->|자유 문장만| S4L["④ 문장 → 항목 연결<br/>LLM · prompts/map_message"]
  S4L --> S4
  S4["⑤ 상태 판정 + 이력<br/>7개 상태 · 증거 등급"] --> S6
  S6["⑥ 출력"] --> O1[온보딩 현황 표]
  S6 --> O2[다이제스트 · 확인 문구 초안]
  S6 --> O3[입사자별 타임라인]
  S6 --> O4["status.json<br/>(docs/07)"] --> V[로컬 뷰어 · 읽기만<br/>ADR-005]
  O2 --> HR((인사 담당자 승인)) --> W[원래 체크리스트 반영]
```

## 2. 단계별 책임

| 단계 | 입력 | 출력 | 코드/LLM | 모듈 |
|---|---|---|---|---|
| ① 케이스 목록 | 입사자 DB | 진행 중 케이스 (D-14 ~ 수습 종료) | 코드 | `collectors` |
| ② 기한 계산 | 케이스 · 항목 규칙 · 공휴일 | 항목별 기한 · 해당 여부 | 코드 | `deadlines` |
| ③ 증거 수집 | 항목 규칙 · 채널 | 증거 목록 (등급 A) + 자유 문장 후보 | 코드 | `collectors` · `judge` |
| ④ 문장 연결 | 자유 문장 · 케이스 · 후보 항목 | `MappingResult` (등급 B) | **LLM** | `mapper` |
| ⑤ 상태 판정 | 기한 · 증거 · 체크박스 상태 | 항목 상태 · 변경 이력 | 코드 | `judge` |
| ⑥ 출력 | 상태 · 이력 | `status.json` (docs/07) · 현황 표 · 다이제스트 | 코드 (문구 초안만 LLM 선택) | `report` · `output` |
| 엮기 | ①~⑥ | 하루치 `StatusFile` | 코드 | `pipeline.run` |

**LLM은 ④에서만 판단에 쓰인다.** ⑥의 확인 문구는 템플릿으로 먼저 만들고, 다듬기가 필요할 때만 LLM을 쓴다.

## 3. 수집기 두 종류

같은 인터페이스(`Collector`)를 두 가지로 구현한다. 판정 엔진은 어느 쪽인지 모른다.

| 수집기 | 읽는 곳 | 언제 |
|---|---|---|
| `MockCollector` | `data/mock/events.jsonl` (데이터팩 05로 만든 이벤트) | **이번 범위.** 리플레이 · 데모 |
| `McpCollector` | 구글 워크스페이스 · 노션 MCP | 다음 단계. 실제 운영 |
| (최신화 지식) Notion 읽기 어댑터 | 노션 MCP (Claude Agent SDK, 읽기 도구 둘) | 시연 연동 (E8-20). 허용 문서만 읽어 `data/knowledge` 와 같은 형식의 스냅샷을 `out/` 에 만든다 |

```python
class Collector(Protocol):
    def cases(self, as_of: datetime) -> list[Case]: ...
    def events(self, case: Case, since: datetime, until: datetime) -> list[Event]: ...
    def checklist_state(self, case: Case, as_of: datetime) -> dict[str, CheckState]: ...
```

## 4. 실행 환경 (인터뷰 제약 반영)

> v1 기준 서술이다. v2 는 로컬 API · DB 컨테이너 · React 화면을 더한다 (ADR-008 ~ 011, `docs/10_technology_stack.md`). 루프백 · 외부 배포 없음 · 노션 원본에 쓰지 않음은 그대로다.

- **서버 없음.** 회사에 자체 서버 · 모델이 없고 개발팀 지원은 우선순위가 불확실하다. 인사 담당자 계정의 Claude(Claude Code 또는 예약 실행)에서 돈다.
- **연결은 이미 쓰는 것만.** 구글 워크스페이스(지메일 · 캘린더 · 챗 · 드라이브 · 시트 · 폼)와 노션 MCP.
- **외부 배포 없음.** 결과는 노션 「온보딩 현황」 DB와 구글 시트에 쓴다. 외부 호스팅은 승인이 필요하므로 쓰지 않는다. 웹 화면은 로컬 뷰어로만 둔다(ADR-005).
- **사용자 수준.** Claude Code로 MCP를 연결해 쓰는 인사 담당자. 증거 규칙은 YAML(나중에 시트 한 장)로 두어 코드 없이 고칠 수 있게 한다.

## 5. 케이스와 이름 매칭

영역 DB들이 공유하는 공통 키가 없다(데이터팩 공통 03, 5절). 그래서:

- 케이스 키 = 입사자 DB 행 ID. 별칭 = 한글 이름 · 회사 메일 · 개인 메일(매칭에만, 저장하지 않음).
- 캘린더 · 드라이브는 이름 규칙(제목에 입사자 이름 필수, `{이름}_{서류}`) 덕분에 이름 문자열로 찾는다.
- 동명이인은 드라이브 규칙(`{이름}_{생년월일}`)처럼 별칭을 늘려 푼다. 매칭이 둘 이상이면 증거를 붙이지 않고 등급 C로 둔다.

## 6. 핵심 데이터 모델 (src/recon/models.py)

| 모델 | 필드 |
|---|---|
| `Case` | `case_id` · `name` · `confirmed_on` · `start_on` · `career` · `laptop` · `first_office_day` · `template_version` |
| `Event` | `ts` · `channel` · `kind` · `actor` · `target` · `title` · `text` · `ref` · `case_hint` |
| `Evidence` | `item_id` · `grade` (A/B) · `ref` · `ts` · `role` (done/start/blocker) · `note` |
| `ItemState` | `item_id` · `due` · `status` · `checked` · `completed_on` · `evidence` · `mismatch` · `history` |
| `MappingResult` | `case` · `item_id` · `signal` (done/blocker/question/unrelated) · `confidence` · `quote` · `reason` |

## 7. 최신화 대사 흐름 (E8 · 2차 인터뷰 뒤 중심)

위 ①~⑥은 상태 대사다. 최신화 대사는 같은 수집기 · 출력 · 뷰어를 쓰고, 「기대 상태」를 최신 규칙으로 바꿔 본다. 결정은 ADR-006(원본에 쓰지 않음) · ADR-007(RAG는 찾고 판정은 코드), 입력 계약은 docs/08 6절.

```mermaid
flowchart TD
  SIG["변경 신호<br/>공지 메일 · 스페이스 공지 (Event)"] --> K["그날 유효한 판<br/>KMS · E3-07 · E3-08"]
  K --> R["관련 문서 · 문단 후보<br/>RAG · LLM 은 찾기만 (E8-04)"]
  R --> J["고쳐야 하나 · 소급 대상<br/>코드 판정 · 정보 없으면 확인 필요 (E8-03)"]
  J --> D["수정 초안 + 근거<br/>freshness.json · docs/07 9절 (E8-05)"]
  D --> V[로컬 뷰어 · 읽기만 (E8-07)]
  D --> HR((인사 담당자가 원본 수정))
  HR --> C["다음 실행: 반영 확인<br/>항목 ID · 구조화 값 · 판 (E8-06)"]
  C --> V
```

| 단계 | 코드/LLM | 원본에 쓰나 |
|---|---|---|
| 변경 신호 · 판 선택 | 코드 | 읽기만 |
| 관련 문서 후보 | **LLM**(RAG) | 읽기만 (`access_scope: llm_allowed` 문서만) |
| 고쳐야 하나 · 소급 대상 | 코드 | — |
| 수정 초안 | 코드 + 초안 문구만 LLM | 파파라치 전용 출력에만 (`freshness.json`, 「반영하지 않음」 결정은 `decisions.jsonl` · 07 9절) |
| 반영 확인 | 코드 | 읽기만 |


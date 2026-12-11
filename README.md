# onboarding-recon-human-owned-agent-operated

> **Human-owned · Agent-operated · System-validated.** 사람이 규칙 · 계약 · 원본 수정과 승인을 갖고, 에이전트가 반복 작업을 맡고, 결과는 코드 · 테스트 · 스키마로 검증한다 ([`conventions/development_principles.md`](conventions/development_principles.md) 1절).

이 레포는 v2.0 개인 개발 레포다. v1(팀 제출본, 2026-12-03)은 [the-first-fde/hr-recon-agent](https://github.com/the-first-fde/hr-recon-agent) 에 그대로 있고, 이 레포는 그 main 이력을 이어받았다. v1 기여: 박정현 · 이종은 · 윤예빈. `docs/01` ~ `08` · ADR-001 ~ 008 에 적힌 이슈 · PR 번호와 「BACKLOG Exx」는 v1 레포 기준이다. v1 이력 문서(개요 · 인터뷰 요지 · 백로그 · 제출물)는 이 레포에 두지 않고 아래 「v1 이력 문서」의 고정 커밋 링크로 본다.

> **파파라치 에이전트.** 규칙이 바뀌면 그 규칙이 들어간 온보딩 문서와 지금 온보딩 중인 사람을 근거와 함께 찾아 수정 초안을 내고, 사람이 고친 뒤에는 제대로 반영됐는지 끝까지 확인하는 **대사(reconciliation) 에이전트**. 체크박스 대신 메일 · 챗 스페이스 · 캘린더 · 노션 · 드라이브의 실제 흔적을 본다.

코드프레소 HR AX 과제에서 시작했다. 처음 왔다면 이 파일 → [`docs/09_requirements_v2.md`](docs/09_requirements_v2.md) → [`docs/02_status_model.md`](docs/02_status_model.md) 순서로 읽고, 작업은 GitHub Issues(v2.0 M0 ~ M3)에서 본다.

**2차 인터뷰(2026-11-30) 뒤 방향:** 담당자는 업무를 거의 빠뜨리지 않고 확인은 하루 5분이면 된다. 시간이 드는 곳은 **바뀐 규칙을 여러 문서에 손으로 옮기는 최신화**다. 그래서 중심을 「업무 누락 탐지」에서 「자료 최신화 대사」로 옮겼다. 판정 엔진(증거 대사)은 그대로 쓰고, 기대 상태를 「최신 규칙」, 실제 상태를 「지금 문서」로 바꿔 본다 (ADR-006 · ADR-007 · v1 BACKLOG E8).

## 30초 그림

```mermaid
flowchart LR
  SIG["변경 신호<br/>전사 공지 메일 · 스페이스 공지"] --> KMS[("지식 (KMS)<br/>판 · 적용일 · 대상 항목")]
  KMS --> RAG["관련 문서 · 문단 찾기<br/>(RAG, LLM은 찾기만)"]
  RAG --> JUD["고쳐야 하나 · 소급 대상은 누구<br/>(코드가 판정)"]
  JUD --> DRAFT["수정 초안 + 근거<br/>파파라치 전용 출력에만"]
  DRAFT --> HR((인사 담당자<br/>원본을 직접 수정))
  HR --> CHK["다음 실행: 반영 확인<br/>반영됨 · 남음 · 확인 필요"]
  JUD --> VIEW[로컬 뷰어 · 읽기만]
  CHK --> VIEW
```

같은 엔진이 원래 하던 일(체크리스트 56개 항목을 실제 흔적과 맞춰 보는 상태 대사)도 그대로 한다.

## 사람이 손으로 할 때와 무엇이 다른가

시연 사례: 데이터팩 v3.2 — 2026-11-18 전 구성원에게 전사 보안 수칙 메일이 왔다.

| | 지금 (손으로) | 파파라치 에이전트 |
|---|---|---|
| 무엇을 고칠지 | 메일을 읽고 체크리스트 양식을 처음부터 훑는다 | 고칠 곳 7개를 근거(공지 · 수칙 번호) · 고칠 사람과 함께 제안: 체크리스트 양식 5 (첫날 보안 안내 · 공지 읽음 회신 추가, 팀 페이지 권한 · 규정 읽기 · AI 교육 1회차 수정) + 온보딩 페이지 양식 · 노션 규정 페이지 「신규 입사자 보안 교육」(경영관리팀) |
| 누가 해당되나 | 입사자 DB를 따로 열어 본다 | 진행 중인 채다온 · 하윤슬을 소급 대상으로 표시, 기한 11-25 |
| 고친 뒤 | 다 고쳤는지 다시 확인할 방법이 없다 | 다음 실행에서 원본을 다시 읽어 반영됨 · 남음 · 확인 필요로 나눈다 |
| 원본 문서 | 사람이 고친다 | **그대로 사람이 고친다.** 에이전트는 원본에 쓰지 않는다 (ADR-006) |

오른쪽 칸은 기준값(`docs/08_integration.md` 6절)이자 시연 영상의 합성 샘플로 보여 주는 기능이다. 데이터팩 전체 기간 리플레이에서 엔진이 실제로 낸 결과는 고칠 곳 3/10 · 소급 대상 0/3 · 반영 확인 3/10 · **확정 오탐 0** 이다 (`docs/05_evaluation.md` 6절, 집계 기준 포함). 온보딩 상태는 56개 항목 중 54개(자동 37개는 모두)를 맞혔고, 체크박스만 믿으면 45개다 (같은 문서 3절).

## 하는 일 / 하지 않는 일

| 한다 | 하지 않는다 |
|---|---|
| 바뀐 규칙의 영향 위치 · 소급 대상 찾기, 수정 초안과 근거 | 노션 원본 문서 **수정** (초안만, ADR-006) |
| 사람이 고친 뒤 반영 확인 | 채용 · 수습 · 정규 전환 같은 **판단** |
| 항목별 증거 수집 · 상태 제안 · 근거 링크, 체크박스와 실제가 어긋난 곳 표시 | 메일 · 챗 **발송** (초안만 쓴다) |
| 증거 없는 항목에 보낼 확인 문구 **초안** | 개인정보 칸 · **개인 메시지(DM)** 읽기 (docs/04 S1 · S4) |
| 승인받은 항목을 원래 체크리스트 체크박스에 반영 (ADR-002) | 외부 웹 **배포** |

## 문서 지도

| 알고 싶은 것 | 문서 |
|---|---|
| 왜 · 무엇을 (v2 문제 재정의) | [`docs/09_requirements_v2.md`](docs/09_requirements_v2.md) 2절 |
| 구조와 코드/LLM 분담 | [`docs/01_architecture.md`](docs/01_architecture.md) |
| 상태 판정 규칙과 쓰기 권한 | [`docs/02_status_model.md`](docs/02_status_model.md) |
| 56개 항목을 어떤 채널로 확인하나 | [`docs/03_evidence_map.md`](docs/03_evidence_map.md) |
| 보안 가드레일 | [`docs/04_security.md`](docs/04_security.md) |
| 리플레이 평가와 지표 | [`docs/05_evaluation.md`](docs/05_evaluation.md) |
| 백엔드 ↔ 프론트 출력 형식 (status.json · 최신화 freshness.json) | [`docs/07_output_contract.md`](docs/07_output_contract.md) |
| 각자 만든 것을 붙이는 지점 · 첫 결합 | [`docs/08_integration.md`](docs/08_integration.md) |
| v2 요구사항 · RTM · 검증 계획 | [`docs/09_requirements_v2.md`](docs/09_requirements_v2.md) |
| v2 기술 스택 · 기존 구조 조사 | [`docs/10_technology_stack.md`](docs/10_technology_stack.md) |
| 측정 전 기술 실험 백로그 | [`docs/11_experiments.md`](docs/11_experiments.md) |
| 로컬 PostgreSQL · pgvector 실행 · 복구 (v2, 선택) | [`docs/12_local_db.md`](docs/12_local_db.md) |
| 이미 내린 결정과 이유 | [`docs/decisions/`](docs/decisions/) |
| 폴더 · 파일 규칙 | [`conventions/directory_rules.md`](conventions/directory_rules.md) |
| 증거 규칙 · 프롬프트 작성법 | [`conventions/agent_authoring.md`](conventions/agent_authoring.md) |
| 브랜치 · 커밋 · PR | [`conventions/git_workflow.md`](conventions/git_workflow.md) |
| 개발 원칙 · DoR/DoD · 독립 리뷰 · 작업 기준 | [`conventions/development_principles.md`](conventions/development_principles.md) |
| 누가 무엇을 언제까지 | v2: GitHub Issues (v2.0 M0 ~ M3) · v1 이력: 아래 「v1 이력 문서」 |

`docs/01` ~ `08` · ADR-001 ~ 008 은 v1 에서 이어받아 v2 에서도 지키는 문서다. 각 문서 머리에 유효 상태 · v1 출처 · 새 ADR 이 대체한 조항을 적었다.

### v1 이력 문서 (이 레포에 없음)

v1 에서만 쓰던 이력 문서는 v2 레포에 두지 않는다 (#50). v1 레포 고정 커밋 `a1e64fa` 판으로 본다.

| 문서 | 무엇 |
|---|---|
| [`docs/00_overview.md`](https://github.com/the-first-fde/hr-recon-agent/blob/a1e64fa/docs/00_overview.md) | v1 개요 · 범위 · 용어 (v2 문제 재정의는 docs/09 2절) |
| [`docs/06_interview_insights.md`](https://github.com/the-first-fde/hr-recon-agent/blob/a1e64fa/docs/06_interview_insights.md) | 1차 · 2차 인터뷰 요지 (docs/09 SRC-01 · 02) |
| [`backlog/BACKLOG.md`](https://github.com/the-first-fde/hr-recon-agent/blob/a1e64fa/backlog/BACKLOG.md) | v1 작업 이력 E0 ~ E8 |
| [`submission/`](https://github.com/the-first-fde/hr-recon-agent/blob/a1e64fa/submission) | v1 제출물 초안 · 영상 대본 |

## 빠른 시작

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
git config core.hooksPath .githooks         # 커밋 전 개인정보 · 데이터 파일 검사

# 데이터팩 원본을 data/raw/ 에 넣는다 (data/README.md 참고, 커밋되지 않음)
python scripts/build_ground_truth.py         # 정답 CSV → data/ground_truth/
python scripts/build_knowledge.py           # 지식 데이터 → data/knowledge (엔진 리플레이에 필수)
python -m eval.replay --allow-replay-assumptions                       # 엔진 리플레이 → out/replay/pipeline/ (기준선: --runner baseline)
python -m eval.replay --allow-replay-assumptions --mapper cached        # 매퍼 응답 캐시로 리플레이 (처음엔 --mapper anthropic, docs/05 4절)
python -m eval.score --compare out/replay/baseline  # 온보딩 상태 채점 M1~M5 → out/score.md (docs/05 3절)
python -m eval.freshness_score               # 자료 최신화 채점 → out/freshness_score.md (docs/05 6절)
python scripts/export_schemas.py             # 출력 계약을 바꿨을 때만: schemas/ 다시 만들기
pip install -e ".[ui]" && streamlit run ui/app.py   # 뷰어: 자료 최신화 · 온보딩 상태 (ui/README.md)
```

위 파일 기반 경로는 DB · Docker 없이 돈다. v2 PostgreSQL · pgvector 개발 환경(선택 설치 `.[db]` + `docker compose`)은 [`docs/12_local_db.md`](docs/12_local_db.md) 를 본다.

v2 LangGraph 워크플로(`src/recon/workflow/`, 공지 한 건 단위 실행 · 평가 모드 저장 응답만)는 선택 설치 `.[workflow]` 가 필요하다. 전체 테스트(`pytest`)는 이 그룹을 설치한 환경을 전제로 한다 — CI 는 `.[dev,ui,llm,langchain,observe,db,workflow]` 를 설치한다. 기존 경로(`pipeline.run` · `eval.replay` · API · 뷰어)는 LangGraph 없이 돈다 (ADR-011).

## 데이터 주의 (public 레포)

이 레포는 public입니다. **데이터팩 원본과 거기서 만든 파일(`data/raw` · `data/mock` · `data/ground_truth`)은 커밋하지 않습니다.** 모두 `.gitignore` 와 pre-commit 훅으로 막혀 있고, 각자 로컬에서 스크립트로 다시 만듭니다. 문서에 나오는 사람 이름(채다온 · 남궁별 등)은 데이터팩의 가명입니다.

## 팀

| 이름 | 맡은 에픽 |
|---|---|
| 박정현 | 프론트 · 시연: E7 뷰어 · E8 최신화 계약 · 화면 · 채점, E1 데이터 · E2 증거 규칙 · E5 평가, 시연 시나리오 · 콘티 |
| 이종은 | 백엔드: E3 판정 엔진 · E4 LLM 매핑 · E8 최신화 엔진 · 지식 데이터 · KMS · RAG · 노션 리마인딩 |
| 윤예빈 | 가짜 노션 환경 · 담당자 자료 요청 · 원페이지 · PPT · 시연 영상 제작 (E6) |
| 함께 | E0 레포 기반 · E6 제출물 |

제출 마감: **2026-12-03 (목) 23:59**

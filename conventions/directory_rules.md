# 디렉토리 규칙

새 폴더가 필요하면 **이 문서를 먼저 고치고** 같은 PR에서 만든다.

## 1. 무엇을 어디에

```
onboarding-recon-human-owned-agent-operated/
├─ README.md · CLAUDE.md      입구. 길어지면 docs로 옮긴다
├─ .claude/                   Claude Code 스킬 · 훅 · 설정
├─ .githooks/                 git 훅 (pre-commit)
├─ .github/workflows/         CI (E15-07). push(main) · PR 마다 pytest(3 OS) · 계약 · 개인정보 검사 · 커버리지 → SonarCloud. 시크릿은 SONAR_TOKEN 하나, 외부 LLM · Notion 호출 없음
├─ sonar-project.properties   SonarCloud CI 분석 설정 (E15-07)
├─ compose.yaml               로컬 PostgreSQL + pgvector 컨테이너 하나 (E11-01, ADR-010). 루프백 포트만. 실행 · 복구는 docs/12_local_db.md
├─ alembic.ini · migrations/  DB 스키마 마이그레이션 (E11-02, Alembic). 리비전은 migrations/versions/. 버전 표는 recon.alembic_version. 실행 · 복구는 docs/12_local_db.md
├─ .env.example               DB 접속 설정 예시 (개발 전용 자리표시). 실제 값은 .env (커밋 금지)
├─ backups/                   로컬 DB 백업 전용 (Git 제외 · 커밋 금지, .gitignore · pii_scan 이 막는다). 이름 규칙은 docs/12_local_db.md 5절
├─ .streamlit/                뷰어 설정. Deploy 버튼 · 사용 통계 끔 (ADR-005)
├─ docs/                      설계 문서. 번호 순서로 읽힌다
│  ├─ decisions/              ADR. 한 번 결정하면 고치지 않고 새 ADR로 뒤집는다
│  └─ samples/                계약 예시 파일 (작은 JSON). 실행 결과는 넣지 않는다. freshness/<날짜>/ 는 scripts/build_freshness_samples.py 로 만든다
├─ conventions/               팀 작업 규칙 (이 문서 포함)
├─ rules/                     판정 엔진의 입력 규칙 (YAML). sources.yaml = 수집 허용 목록(채널 × kind, E10-01, docs/04 S4). kms_approved_editions.yaml = DB 색인에 승인 판으로 넣을 파일 KMS 판 목록(doc_id · version · content_hash, PR 리뷰로 승인, E11-02, docs/12 12-3)
├─ prompts/                   LLM 프롬프트. 파일 하나 = 프롬프트 한 버전. 출력 스키마를 프롬프트에 넣는 판은 그 판에 고정한 스키마를 `{목적}.v{N}.schema.json` 으로 함께 둔다 (출력 모델이 바뀌어도 프롬프트 · 캐시 키가 바뀌지 않게, ADR-012)
├─ src/recon/                 에이전트 코드 (패키지)
│  └─ workflow/               LangGraph 실행 흐름 (E13-01, ADR-011). 기존 판정 모듈을 부르는 얇은 어댑터 · 상태 계약 · 분기만. 판정 로직을 여기 쓰지 않는다. 기존 모듈은 이 패키지를 import 하지 않는다 (선택 설치 `workflow`)
├─ schemas/                   출력 계약 JSON Schema. 생성물 (scripts/export_schemas.py), 직접 고치지 않음
├─ ui/                        로컬 리플레이 뷰어 (E7). out/ JSON을 읽기만 한다 (ADR-005)
├─ eval/                      리플레이 · 채점 코드
├─ scripts/                   일회성 · 보조 스크립트 (데이터 생성, 검사)
├─ tests/                     pytest
├─ data/                      ⚠ 로컬 전용. README.md만 커밋
│  ├─ raw/                    데이터팩 원본 (읽기 전용)
│  ├─ mock/                   리플레이 입력 이벤트
│  ├─ mock_normal/            정상 온보딩 비교 케이스 (합성 가명 하윤슬, E1-06). scripts/build_normal_case.py 가 만든다
│  ├─ mock_synth/{dev,holdout}/<case_id>/  E15-02 합성 입력. 한 폴더에 한 케이스, 정답 라벨 없음 (로컬 전용)
│  ├─ mock_notion/            Notion 반영 리플레이 입력 (E8-29). mock 사본에서 Notion 이 빈 칸의 이벤트만 뺀다(Notion 에서 **비운** 칸만 반영, 새로 체크 · 입력한 칸은 mock 에 이벤트가 없으면 반영 안 됨). eval/notion_replay_input.py 가 만든다
│  ├─ mock_normal_notion/     같은 방식의 정상 비교 케이스 입력 (E8-29)
│  ├─ ground_truth/           정답 CSV
│  │  └─ e1502/               승인 synth_cases.yaml(읽기 전용), 말뭉치·위치·split 정답·holdout 접근 기록 (로컬 전용)
│  └─ knowledge/              업무 지식 (정책 · 절차 · 양식 판). 데이터팩 파생
├─ out/                       ⚠ 로컬 전용. 실행 결과
│  └─ eval/e1502/              E15-02 생성·채점·검색 평가 결과 (원본·합성·split 분리)
└─ legacy/                    ⚠ 로컬 전용(Git 제외). v1 이력 문서 사본. 추적은 v1 레포 고정 커밋 링크 (README 「v1 이력 문서」)
```

## 2. 금지

| 하지 않는다 | 이유 |
|---|---|
| `data/raw/` 수정 | 원본이 바뀌면 정답 비교가 무너진다 (Claude 훅이 막음) |
| `data/` · `out/` 아래 파일 커밋 | public 레포 (pre-commit 훅이 막음) |
| `src/` 밖에서 판정 로직 작성 | 테스트 대상이 흩어진다 |
| `ui/` 에서 상태 · 불일치 · 집계 계산 | 판정이 두 곳에 생긴다. 화면은 보여 주기만 (07 1절) |
| `schemas/` 손으로 수정 | 모델과 어긋난다. 모델을 고치고 스크립트로 다시 만든다 |
| 프롬프트를 코드 문자열로 박기 | `prompts/` 파일로 두고 버전을 남긴다 |
| 문서 내용을 두 곳에 복사 | 한 곳에 쓰고 링크한다. 기준 문서는 레포 |

## 3. 파일 이름

| 종류 | 규칙 | 예 |
|---|---|---|
| 설계 문서 | `NN_snake_case.md` (번호 = 읽는 순서) | `02_status_model.md` |
| ADR | `ADR-NNN-kebab-case.md` | `ADR-002-approval-before-write.md` |
| 프롬프트 | `{목적}.v{N}.md` | `map_message.v1.md` |
| Python | `snake_case.py`, 패키지 `recon` | `src/recon/deadlines.py` |
| 테스트 | `tests/test_{모듈}.py` | `tests/test_deadlines.py` |
| 데이터 (로컬) | `{케이스}_{기준일}.{ext}` | `chae_daon_2026-11-23.csv` |

## 4. 언어

- 문서 · 주석: 한국어
- 코드 식별자 · 커밋 접두어 · 브랜치 이름: 영어
- 데이터팩 용어(항목 이름 · 상태 이름 · DB 이름)는 한국어 그대로 쓴다. 코드에서는 상수로 한 번만 정의한다(`src/recon/models.py`).

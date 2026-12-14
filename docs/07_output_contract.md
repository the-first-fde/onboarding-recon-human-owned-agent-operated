# 07. 출력 계약 — 백엔드 ↔ 프론트 (status.json · freshness.json)

> **v2 상태: 유효** — v1 에서 이어받아 v2 에서도 지키는 문서다. v1 출처: [v1 `a1e64fa` 판](https://github.com/the-first-fde/hr-recon-agent/blob/a1e64fa/docs/07_output_contract.md). 이 문서의 이슈 · PR 번호(#N)와 「BACKLOG Exx」는 v1 레포 기준이다.
>
> 일부 대체: 화면 기술(이 문서의 Streamlit 서술)은 ADR-009 가 바꾼다. 화면의 쓰기 범위는 ADR-009 결정 3 이다. 파일 계약(필드 · 형식)은 그대로다. 예정된 변경: 9절 검토 결정의 값 · 저장 위치는 ADR-010 에 따라 E13-04 · E13-06 에서 바뀐다.

- 상태: **확정** (2026-11-30, #3 리뷰에서 이종은 승인 · 8절 세 가지 합의 반영). 바꿀 때는 5절 3을 따른다.
- 9절 `freshness.json` 은 **제안** (E8-02, 2026-11-30). 12-01 첫 통합 전에 이종은 리뷰로 확정한다.
- 예시 파일: [`docs/samples/status.sample.json`](samples/status.sample.json) — 채다온 09-03 18:00 기준, 항목 4개 · [`docs/samples/freshness/`](samples/freshness/) — v3.2 를 11-18 · 11-19 · 11-23 세 날짜로 (9절)
- 코드: [`src/recon/output.py`](../src/recon/output.py) (Pydantic 모델) · [`schemas/`](../schemas/) (JSON Schema, 생성물) · 테스트 `tests/test_output_contract.py` · `tests/test_freshness_contract.py` — 샘플이 이 문서를 지키는지 매번 검사한다

## 1. 왜 지금 정하나

백엔드(E3 · E4 · E5)는 이 파일을 **쓰고**, 프론트(E7 리플레이 뷰어)는 이 파일을 **읽기만** 한다. 형식만 먼저 정해 두면 둘이 서로를 기다리지 않는다.

- 프론트는 엔진이 완성되기 전에 이 샘플로 화면을 만든다.
- 백엔드는 화면을 신경 쓰지 않고 이 형식대로만 내보낸다.

**원칙: 판정은 백엔드에서 끝낸다.** 프론트는 상태 · 불일치 · 제안 문구를 계산하지 않고 보여 주기만 한다. 걸러 보기 · 정렬 · 색칠만 프론트가 한다.

## 2. 파일 구조

```
out/                                ← 커밋하지 않음 (public 레포)
├─ replay/
│  ├─ pipeline/                     판정기별 폴더 (runner). 엔진 결과
│  │  ├─ manifest.json              실행 정보: 날짜 · 케이스 목록 · runner · mapper
│  │  ├─ run.json                   실행 조건: 기간 · 매퍼 · 초안 모드 · 호출 수 · 막힌 이벤트 · limits (채점기가 읽음)
│  │  ├─ 2026-08-10/status.json     그날 18:00 기준 상태
│  │  ├─ 2026-08-10/report.md       사람용 현황 표 · 다이제스트 · 타임라인 (E3-05). status.json 만 읽어 만든다. 계약 아님
│  │  ├─ 2026-11-18/freshness.json  그날 최신화 결과 (9절). 신호 · 제안이 있는 날부터
│  │  ├─ …
│  │  ├─ 2026-11-23/status.json
│  │  └─ bundle.json                manifest + 전 날짜 status 를 한 파일로
│  └─ baseline/                     체크박스만 믿는 기준선. 구조는 같다
└─ score.json                       채점 M1~M5 (E5-02)
```

- 날짜 폴더는 08-10 ~ 11-23, **106개**. 하루 = 파일 하나. 판정기마다 폴더가 달라 엔진 결과와 기준선이 서로 덮어쓰지 않는다.
- `bundle.json` 이 있는 이유: 브라우저에서 `file://` 로 연 HTML은 여러 파일을 `fetch` 하지 못한다. Streamlit이면 날짜별 파일을 읽어도 된다.

## 3. status.json

### 최상위

| 키 | 형식 | 설명 |
|---|---|---|
| `schema_version` | 문자열 | `"1.0"`. 키 이름을 바꾸거나 지우면 올린다 |
| `as_of` | 날짜시각 | 기준 시각. `2026-09-03T18:00:00+09:00` |
| `runner` | 문자열 | 누가 만들었나: `pipeline` 엔진 · `baseline` 체크박스만 믿는 기준선 · `sample` 손으로 만든 샘플. 뷰어 · 채점이 섞지 않게 |
| `rules_version` | 문자열 | 어떤 규칙 · 양식 판으로 판정했나 |
| `cases` | 배열 | 케이스(입사자)별 결과. 지금은 채다온 1명 |

### 케이스

| 키 | 형식 | 설명 |
|---|---|---|
| `case_id` | 문자열 | 케이스 키 (리플레이에서는 데이터팩 사번 `E-15`) |
| `name` | 문자열 | 입사자 이름 (가명) |
| `department` | 문자열 \| null | 선택 필드, 기본값 `null`. 입력 `Case.department`를 그대로 전달한다. Notion 입사자 DB 「소속」(읽기 허용). 값이 없으면 화면은 「—」로 표시하며 부서 필터에서 제외한다 (E8-34 승인, 2026-12-04) |
| `start_on` | 날짜 | 입사일 |
| `template_version` | 문자열 | 그날 적용된 양식 판. 채다온은 09-03부터 `v3.1`, 11-19부터 `v3.2` |
| `summary.status` | 객체 | 상태별 항목 수. 6개 키를 **항상** 다 넣는다 (0도) |
| `summary.mismatch` | 객체 | 불일치 종류별 항목 수. 4개 키를 항상 다 넣는다 |
| `items` | 배열 | 항목 상태. `item_id` **번호(정수) 순서**(`ON-57` < `ON-100`, ADR-012 결정 3), 그날 양식에 있는 항목 전부 |

### 항목 (ItemState) — 핵심

| 키 | 형식 | 설명 | 프론트에서 |
|---|---|---|---|
| `item_id` | 문자열 | `ON-01` ~ `ON-9999` (ADR-012). 1 ~ 99 는 두 자리(`ON-01`), 100 이상은 앞 0 없음(`ON-100`). 정규식 `^ON-(0[1-9]\|[1-9][0-9]{1,3})$`, ASCII 숫자 · 전체 일치. 형식이 맞아도 그날 양식 판 · 증거 규칙에 등록된 항목만 나온다. 데이터팩 기준선은 지금도 ON-01 ~ 56 | 행 키 |
| `title` | 문자열 | 항목 이름 (양식 그대로) | 표시 |
| `phase` | 문자열 | 양식의 시점 묶음 (아래 값) | 묶어 보기 |
| `owner` | 문자열 | 담당: 인사 · 총무 · 리더 · 버디 · 입사자 | 담당별 필터 |
| `together` | 문자열 배열 | 함께 (양식의 「(+…)」) | 표시 |
| `tier` | 문자열 | `auto` · `partial` · `manual` (증거 경로 등급) | 아이콘 |
| `applies` | 참/거짓 | 조건 항목이 이 케이스에 해당하나. 거짓이면 상태는 「해당 없음」 | 흐리게 |
| `due` | 날짜 · null | 기한 (주말 · 공휴일 → 앞 평일 반영 끝난 값). 해당 없음이면 null | 표시 |
| `status` | 문자열 | **증거로 본 실제 상태** (아래 6개 값) | 색 |
| `completed_on` | 날짜 · null | 완료일 = 가장 이른 done **매치**의 날짜. `all_of` 매치는 마지막 조건이 만족된 시각이므로, 검증은 「done 증거 가운데 하나의 날짜」로 한다 | 표시 |
| `checkbox` | 객체 | 원래 체크리스트의 체크박스 `{checked, checked_on}` | "체크박스 상태" 열 |
| `mismatch` | 문자열 배열 | 체크박스와 실제가 어긋난 종류 (아래 4개 값). 없으면 `[]` | **강조** |
| `days_wrong` | 정수 | 오늘까지 체크박스가 실제 상태와 달랐던 날 수 (누적, 연속일이 아님) | "누적 불일치 N일" 배지 · M4 |
| `evidence` | 배열 | 근거 목록 (아래). 시각 순 | 근거 펼치기 |
| `history` | 배열 | 상태 · 불일치 · 체크박스 중 하나라도 **바뀐 날만** `{date, status, mismatch, checked}`. 첫 줄은 케이스 시작일, 마지막 줄은 지금 값과 같다 | 타임라인 · 「다시 확인 후 완료」 구간 |
| `suggestions` | 배열 | 인사 담당자에게 올릴 제안 (아래). 우선순위 순, 없으면 `[]` | 다이제스트 패널 |

### 증거 (Evidence)

| 키 | 형식 | 설명 |
|---|---|---|
| `grade` | 문자열 | `A` 규칙 일치 · `B` LLM이 문장 해석 · `H` 사람이 체크박스로 확인 |
| `role` | 문자열 | `start` 시작 · `done` 끝남 · `blocker` 막힘 |
| `channel` | 문자열 | `gmail` · `chat` · `calendar` · `notion` · `form` · `drive` · `checklist` |
| `kind` | 문자열 | `sent` · `dm` · `space_post` · `event_ended` · `db_field_set` … (docs/05 1절) |
| `ref` | 문자열 | 원본을 가리키는 ID. 리플레이에서는 mock 이벤트의 `ref` |
| `ts` | 날짜시각 | 흔적이 생긴 시각 |
| `title` | 문자열 · null | 메일 제목 · 일정 제목 · `DB.속성` |
| `quote` | 문자열 · null | 근거 문장, **60자 이하, 개인정보 가림 처리 후** |
| `actor` | 문자열 · null | 누가 남겼나 (가명 · 역할명) |
| `confidence` | 숫자 · null | 등급 B만 0~1. 나머지 null |
| `source` | 문자열 · null | 데이터팩 위치 (`05#6`) — 리플레이 디버깅용 |

### 제안 (Suggestion)

| 키 | 형식 | 설명 |
|---|---|---|
| `action` | 문자열 | `check` 체크할까요 · `ask` 담당에게 물을까요 · `fix_date` 완료일 고칠까요 · `review` 근거 확인 |
| `target` | 문자열 · null | 물어볼 사람 (`ask` 일 때) |
| `text` | 문자열 | 다이제스트에 그대로 보여 줄 문장 |
| `template` | 문자열 · null | 확인 문구 템플릿 ID (`prompts/ask_templates.md`) |

## 4. 값 목록 (오타 나면 화면이 깨지므로 이 문자열 그대로)

| 키 | 값 |
|---|---|
| `status` | `완료` · `늦게 완료` · `진행 중` · `지연` · `예정` · `해당 없음` |
| `mismatch` | `체크 제안` · `근거 확인` · `날짜 차이` · `막힘 신호` |
| `phase` | `합격 확정 직후` · `입사 전 D-14` · `입사 전 D-7` · `입사 전 D-3 ~ D-1` · `첫날 오전 · 공통` · `첫날 오후 · 팀별` · `첫 주` · `30일` · `60일` · `90일 · 수습 종료` |
| `tier` | `auto` · `partial` · `manual` |
| `judgement` (9절) | `확정` · `확인 필요` |
| `reflection.status` (9절) | `반영됨` · `남음` · `반영하지 않음` · `확인 필요` |
| `retro[].status` (9절) | `반영됨` · `남음` · `확인 필요` |
| `op` (9절) | `add` · `modify` · `remove` |
| `check.method` (9절) | `item_presence` · `new_item` · `field_values` · `field_contains` · `template_version` · `text` |

- 「다시 확인 후 완료」는 `status` 값이 **아니다.** `history` 에 `mismatch` 가 「체크 제안」인 구간이 있었던 항목이 그것이다 (docs/02 2절).
- 상태 · 불일치 값은 한국어 그대로 둔다. `src/recon/models.py` 의 `Status` · `Mismatch` 값과 같은 문자열이다.

## 5. 공통 규칙

1. 날짜는 `YYYY-MM-DD`, 날짜시각은 `+09:00` 붙인 ISO 8601. 시각에서 「그날」을 뽑을 때는 `recon.clock.kst_date()` 만 쓴다 — `as_of.date()` 는 UTC 로 들어온 KST 00~09시를 전날로 만든다.
2. **키를 빼지 않는다.** 값이 없으면 `null` 이나 `[]`. 프론트가 키 존재를 검사하지 않아도 되게.
3. 키 추가는 자유. 이름 변경 · 삭제는 `schema_version` 을 올리고 서로 알린다.
4. 백엔드는 Pydantic 모델로 만들고 `model_dump_json()` 으로 쓴다. 손으로 dict 를 만들지 않는다.
5. 개인정보: `quote` 는 `redact()` 거친 60자 이하. 개인 메일 · 연락처는 어떤 키에도 넣지 않는다.

## 6. manifest.json · bundle.json · run.json · score.json

```json
// manifest.json
{"schema_version": "1.0", "generated_at": "2026-12-01T17:40:00+09:00",
 "from": "2026-08-10", "to": "2026-11-23", "at": "18:00",
 "cases": [{"case_id": "E-15", "name": "채다온"}],
 "dates": ["2026-08-10", "2026-08-11", "…", "2026-11-23"],
 "runner": "pipeline", "mapper": "claude-sonnet-5-5 · prompts/mapping_v1",
 "rules_version": "evidence_rules v1"}

// bundle.json
{"manifest": { …위와 같음… }, "days": {"2026-08-10": { …status.json… }, "…": {}}}

// run.json (E5-04, #79 리뷰) — 실행 조건. limits 가 비어 있지 않으면 기능 검증용 (05 4절)
// limits: partial_range · fake_mapper · call_budget_exceeded · draft_disabled
//         · draft_cache_miss(저장된 초안이 없어 건너뛴 지식 개정이 있음, E5-07)
//         · draft_failed(프롬프트 읽기 · 클라이언트 실패로 초안을 못 받은 지식 개정이 있음, E5-08) · freshness_failed · custom_component
{"schema_version": "1.0", "generated_at": "2026-12-01T17:40:00+09:00",
 "runner": "pipeline", "from": "2026-08-10", "to": "2026-11-23", "at": "18:00", "full_range": true,
 "mapper_mode": "cached", "drafter_mode": "cached",
 "api_calls": 0, "blocked_events": 0, "cache_hits": 40, "cache_writes": 0,
 "freshness_failed": [], "limits": []}

// score.json (E5-02, 숫자는 자리 표시)
{"as_of": "2026-11-23T18:00:00+09:00",
 "m1": {"auto": {"match": 0, "total": 38}, "all": {"match": 0, "total": 56}},
 "m2": {"match": 0, "total": 0},
 "m3": {"ON-38": null, "ON-24": null, "ON-15": null},
 "m4": {"item_days": 0},
 "m5": {"false_positive": 0},
 "wrong": [{"item_id": "ON-xx", "truth": "완료", "judged": "지연", "reason": ""}]}
```

## 7. 이번 제안으로 바뀌는 것 (합의하면 반영)

> 출력 쪽은 `src/recon/output.py` 에 이미 반영했다(엔진 내부 `ItemState` 와 분리). 아래는 엔진 내부 모델 · 규칙 · 판정 문서에 남은 것이다.

- `models.py`: `ItemState` 를 위 표대로 고친다. `Evidence.grade` 에 `H` 추가, `Evidence.channel` 에 `checklist` 추가.
- `docs/02_status_model.md`: **사람 확인 항목(manual)은 체크박스 체크를 done 증거(등급 H)로 본다** 한 줄 추가. 이게 없으면 출입 등록(ON-41) 같은 항목은 영원히 「지연」이 된다.
- `rules/evidence_rules.yaml`: 항목마다 `phase` 추가 (E2).

## 8. 합의한 것 (2026-11-30, #3 리뷰)

- [x] 날짜별 파일 + `bundle.json` 둘 다 낸다 (Streamlit 은 둘 다 읽는다)
- [x] `history` 에 불일치 · 체크박스 변화도 넣는다 → `{date, status, mismatch, checked}`
- [x] 제안은 배열 `suggestions` 로 둔다 (여러 제안을 받아 두고, 화면은 우선순위대로 보여 준다)
- [x] `runner` (status · manifest) 와 `mapper` (manifest) 를 넣어 엔진 · 기준선 결과를 섞지 않는다
- [x] `completed_on` 검증은 「done 증거 가운데 하나의 날짜」 (`all_of` 시각 규칙과 충돌하지 않게)

## 9. freshness.json — 최신화 대사 (E8-02 · 제안)

ADR-006(원본에 쓰지 않음) · ADR-007(RAG 는 후보, 판정은 코드)의 출력이다. 엔진(E8-03 · E8-05 · E8-06)이 쓰고, 뷰어 최신화 화면(E8-07)과 채점(E8-08)이 읽는다. `status.json` 은 바꾸지 않는다.

- 위치: `out/replay/<runner>/<YYYY-MM-DD>/freshness.json` (`status.json` 옆, `freshness_path()`). 신호 · 제안이 하나도 없는 날은 파일을 만들지 않아도 된다.
- 하루 파일은 **그날까지 열린 제안 전부**를 담는다. 「반영됨」 · 「반영하지 않음」이 된 제안도 남겨 둔다 (반영 확인이 화면의 결론이므로).
- 5절 공통 규칙(키를 빼지 않음 · `+09:00` · 모델로만 씀 · `quote` 60자)을 그대로 따른다.
- **as_of 뒤의 것은 쓰지 않는다.** 신호 `ts` · 결정 `at` 은 `as_of` 이하, `checked_on` 은 `as_of` 날짜 이하, `source.effective_from` 은 `as_of` 날짜 이하 (모델이 막는다). 근거가 실제로 있는지 · 접근 권한 · 관측 가능 시점은 엔진이 검증한다.
- **정보가 모자라면 확인 필요 + 이유.** `judgement` · `reflection.status` · `retro[].status` 가 「확인 필요」면 `reason` 필수, 아니면 `null` (ADR-007 3).
- **사후 정보 금지.** 제안 · 반영 기준에는 그날 엔진이 알 수 있는 것만 쓴다. 담당자가 나중에 붙일 새 항목 번호(ON-30 등)나 판 표시 「(v3.2)」를 미리 쓰지 않는다. 새 항목 번호는 반영 확인 때 원본에서 읽어 `reflection.new_item_id` 에 채운다. 모델이 `add` 제안에 항목 ID 가 있으면 막는다.

### 최상위

| 키 | 형식 | 설명 |
|---|---|---|
| `schema_version` · `as_of` · `runner` · `rules_version` | | status.json 과 같다 |
| `knowledge_version` | 문자열 | 그날 읽은 지식 판 표시. `onboarding-checklist v3.1 · ai-security-guide 2026-11-18`. 노션 실조회 결과(E8-21)는 앞에 `notion · ` 를 붙인다 (`notion · onboarding-checklist v3.1 · …`) |
| `signals` | 배열 | 변경 신호. 시각 순 |
| `proposals` | 배열 | 수정 초안. `proposal_id` 순 |
| `summary` | 객체 | `signals` 수 · `judgement` 2키 · `reflection` 4키 · `retro` 3키. 키는 0이어도 모두 둔다. `FreshnessFile.summarize()` 로 만든다 |

### 변경 신호 `signals[]`

| 키 | 형식 | 설명 |
|---|---|---|
| `signal_id` | 문자열 | 이벤트 `ref` 그대로 (`05#8-08-1`). docs/08 6절: 새 kind 를 만들지 않는다 |
| `channel` · `kind` · `ts` · `title` · `actor` | | 이벤트 값. 개인 메시지(`chat/dm`)는 신호가 될 수 없다 (docs/04 S4) |
| `knowledge` | 객체 \| null | 이 신호로 생긴 지식 판 `{doc_id, version, effective_from, effective_to}` — KnowledgeDoc 의 `id` · `version` · 기간을 **그대로** 옮긴 값 (`doc_id` = `KnowledgeDoc.id`, 엔진은 `KnowledgeRef.of(doc)` 로 만든다). 못 찾으면 `null` |
| `judgement` · `reason` | | `knowledge` 가 `null` 이면 `확인 필요` + 이유 (ADR-007 3). **근거 지식(`source`)이나 반영 확인 기준(`check`)을 정하지 못하면 제안을 만들지 않는다** — 임의 값을 채우지 않고 이 신호에 `확인 필요` + 이유만 남긴다. `knowledge` 가 `null` 인 신호를 가리키는 제안은 모델이 막는다 |

### 수정 초안 `proposals[]`

| 키 | 형식 | 설명 |
|---|---|---|
| `proposal_id` | 문자열 | **변경 제안 ID.** `{target.doc_id}@{source.doc_id}@{source.version}/{기준}/{op}` — `recon.output.make_proposal_id()` 하나로 만든다 (엔진 · 출력 · 채점 공통). KMS 가 `(id, version)` 으로 판을 가리키므로 근거 문서 id 까지 넣는다. 기준은 기존 항목이면 `item_id`, 새로 넣는 것이면 `new-1` · `new-2` …, 항목이 아닌 문단을 고치면 `part-1` … (같은 문서 · 같은 근거 판 안에서 엔진이 정한 순서). 모델이 다른 칸과 맞는지 검사한다. 날마다 같아야 한다 — 결정 · 채점 · 화면이 이 값으로 잇는다 |
| `signal_id` | 문자열 \| null | 근거 신호. 신호 없이 판 비교로 찾은 제안이면 `null` |
| `source` | 객체 | 바뀐 지식 판 (`KnowledgeRef.of(doc)`). **`effective_from ~ effective_to` 가 판별 유효 범위** — 시작일 포함 · 종료일 제외, `null` = 지금까지 (KMS 계약과 같음). `signal_id` 가 있으면 그 신호의 `knowledge` 와 같아야 한다 |
| `target` | 객체 | 고칠 곳 `{doc_id, title, version, item_id, section, owner}`. `version` 은 제안할 때 읽은 원본 판(판이 없는 문서는 `null`). 기존 항목이면 `item_id`, 새로 넣거나 항목이 아닌 문단이면 `section`(예: 「첫날 오전 · 공통」). **`owner` 는 원본을 고칠 사람** — 초안을 받는 쪽 (인사 담당자 · 경영관리 담당 …) |
| `op` | 문자열 | `add` · `modify` · `remove`. `add` 는 `item_id` 없이 `section` 으로 쓴다 |
| `current` · `proposed` | 문자열 \| null | 지금 내용(원본 그대로) · 바꿀 내용. **처음 제안한 날의 값을 그대로 유지**하고, 다음 실행에서 다시 읽은 원본은 `reflection` 에만 쓴다. `add` 면 `current=null`, `remove` 면 `proposed=null` |
| `check` | 객체 | 반영 확인 기준 (아래). 다음 실행이 이것으로 원본을 대조한다 |
| `evidence_refs` | 배열 (1개 이상, 빈 문자열 없음) | 근거 ID: 신호 ref · 지식 위치(`kms:<doc_id>@<version>#<문단>`) · 규칙. CLAUDE.md 5 |
| `quote` | 문자열 \| null | 근거 지식 **원문** 인용(요약 · 다른 문서의 바꿔 쓴 문장이 아니라), `redact()` 뒤 60자 이하. 판정에 쓰지 않는다 |
| `judgement` · `reason` | | `확정` 이면 `reason=null`, `확인 필요` 면 이유 필수. **반영 확인이 「반영됨」이면 `확정`** 으로 올린다. 다음 실행에서 반영됨에서 빠지면(판 원복 등) 근거 판정으로 되돌린다 |
| `retro` | 배열 | 소급 대상 (아래) |
| `reflection` | 객체 | 반영 확인 결과 (아래) |

**반영 확인 기준 `check`** (ADR-006 4). `method` 에 맞는 칸만 채우고 나머지는 `null` · `[]` · `{}`.

| `method` | 채우는 칸 | 반영됨이 되는 때 | 쓰는 곳 |
|---|---|---|---|
| `item_presence` | `item_id` · `expect_present` | 그 항목이 있다(`true`) · 없다(`false`) | 기존 항목 삭제 |
| `new_item` | `keywords` (1개 이상) | 제안 때 판(`target.version`)에 없던 항목 가운데 **제목에 핵심어가 모두 든** 항목이 `target.section` 에 생겼다. 그 항목 ID 를 `reflection.new_item_id` 에 쓴다. 여러 개면 확인 필요 | 항목 추가 |
| `field_values` | `item_id` · `fields` (열 이름 → 기대값) | 칸 값이 정규화 뒤 **같다**. 또는 `modify` 에서 지정 칸이 **모두** 제안 때 판과 달라졌다(제안 때 판의 칸 값이 있을 때. 칸이 비어 있었으면 그 행의 `항목` 칸이 있는 실제 행이고 오늘 칸이 채워졌을 때만 — `항목`까지 빈 재구성 근사 행은 바뀜으로 보지 않는다) | 담당 · 기준일 같은 구조화 값 |
| `field_contains` | `item_id` · `fields` | 칸 값에 기대 문장이 정규화 뒤 **들어 있다**. 또는 `field_values` 와 같은 「지정 칸이 모두 바뀜」 | 비고 · 안내 문서처럼 문장을 더하는 수정 |
| `template_version` | `version` | 판이 그 판이거나 그 뒤 판이다 — 문자열 비교가 아니라 **KMS 적용일 · 판 순서**로 본다 | 입사자 체크리스트가 어느 판인지 |
| `text` | `text` | 문서(`target.section` 이 있으면 그 문단)에 정규화 뒤 **들어 있다** | 항목이 없는 문서 (온보딩 페이지 양식 · 규정 페이지) |

정규화는 `recon.output.normalize_text()` 하나로 한다 (엔진 · 화면 · 테스트 공통): 괄호 판 표시 「(v3.2)」 삭제 → 공백 하나로 → 부호 앞 공백 · 끝 마침표 삭제. 그 밖(뜻이 다른 문장 · 오타)은 반영됨으로 보지 않고 **확인 필요**다. LLM 으로 「비슷하다」를 판정하지 않는다 (ADR-004).

**소급 대상 `retro[]`** — 바뀐 내용이 생기기 전에 온보딩을 시작한 진행 중 입사자 (ADR-007 3).

소급 대상은 **추가(`op=add`) 제안에만** 만든다. 수정 · 삭제 제안은 `retro=[]` 이다 — 이미 있는 항목의 문구를 고친 것은 진행 중 입사자 체크리스트에서 관측할 수 없고, 데이터팩도 v3.2 소급을 새 항목(ON-30 · ON-32)으로만 했다 (02/03 채다온 ON-46 비고 · 보충 14 2절).

| 키 | 형식 | 설명 |
|---|---|---|
| `case_id` · `name` | | 입사자 |
| `item_id` | 문자열 \| null | 그 사람 체크리스트의 항목. 새 항목이면 반영 전에는 `null`, 반영 뒤에는 `reflection.new_item_id` 와 같다 |
| `due` | 날짜 \| null | 정해진 소급 기한 (규칙 `retro_due` 또는 담당자가 정한 날). 아직 없으면 `null` |
| `status` | 문자열 | **그 사람 체크리스트에 반영됐나.** `반영됨`(항목이 생김) · `남음`(기한은 있는데 아직 없음) · `확인 필요`(기한이 없음 — 담당자가 정해야 함). 항목을 실제로 끝냈는지는 status.json 이 판정하고, 화면이 옆에 붙여 보여 준다 |
| `reason` | 문자열 \| null | `status=확인 필요` 일 때만, 그때는 반드시. 예: 「새 항목이라 소급 기한 규칙이 없음 — 담당자가 기한을 정해야 함」 |
| `evidence_refs` | 배열 (1개 이상, 빈 문자열 없음) | 케이스 · 규칙 · 요청 이벤트 |

**반영 확인 `reflection`**

| 키 | 형식 | 설명 |
|---|---|---|
| `status` | 문자열 | `반영됨` · `남음` · `반영하지 않음` · `확인 필요` |
| `checked_on` | 날짜 \| null | 원본을 마지막으로 대조한 날. 아직 안 봤으면 `null` (그때는 `남음` 또는 `반영하지 않음`) |
| `observed_version` | 문자열 \| null | 그때 읽은 원본 판 (판이 없는 문서는 `null`) |
| `observed` | 문자열 \| null | 원본에서 본 값 (표시용, redact 뒤) |
| `new_item_id` | 문자열 \| null | `new_item` 이 반영됐을 때 원본에서 찾은 항목 ID. 그 밖에는 `null` |
| `reason` | 문자열 \| null | `status=확인 필요` 일 때만, 그때는 반드시. 예: 「비고가 바뀌었지만 제안 문장이 그대로 들어 있지 않음」 |
| `decision` | 객체 \| null | `status=반영하지 않음` 일 때만, 그때는 반드시 |

### 「반영하지 않음」 결정 저장 위치

담당자가 「이 제안은 반영하지 않는다」고 정하면 **파파라치 전용 저장소**에 한 줄을 남긴다. 원본(노션 체크리스트 양식 · 규정)에는 쓰지 않는다 (ADR-006 3).

- 리플레이 · 시연: `data/mock/decisions.jsonl` — 한 줄 = `Decision` 하나. 파일이 없으면 결정 없음.
- 실제 도입: 에이전트 전용 노션 DB (docs/02 4절 ①). 행 ID 를 `ref` 에 둔다.

```json
{"proposal_id": "security-training-page@ai-security-guide@2026-11-18/new-1/add", "decision": "반영하지 않음",
 "by": "경영관리팀", "at": "2026-11-20T10:00:00+09:00", "note": "규정 페이지는 연말 개편 때 정리",
 "ref": "data/mock/decisions.jsonl#1"}
```

엔진은 `proposal_id` 가 같은 결정이 있으면 그 제안을 `반영하지 않음` 으로 두고 다시 묻지 않는다. `decision.proposal_id` 는 제안의 ID 와 같아야 한다 (모델이 검사). 같은 제안의 결정이 여러 줄이면 그날(`at <= as_of`)까지의 **첫 줄만** 유효하고 두 번째 줄부터는 무시한다.

### 샘플 — 세 날짜로 보는 v3.2

`docs/samples/freshness/<날짜>/freshness.json` (리플레이 폴더와 같은 모양). `python scripts/build_freshness_samples.py` 로만 만든다 — 손으로 고치지 않는다 (테스트가 검사).

| 날짜 | 원본 | 고칠 곳 | 소급 (채다온) |
|---|---|---|---|
| 11-18 | 양식 v3.1 · 보안 수칙 메일 도착 | 고칠 곳 7: 체크리스트 수정 3 (ON-24 · ON-46 · ON-47) · 추가 2 (`new-1` · `new-2`, 「첫날 오전 · 공통」) · 온보딩 페이지 양식 체크박스 1 · 노션 규정 페이지 「신규 입사자 보안 교육」 문단 1 (고칠 사람 경영관리팀). 판정은 7곳 모두 **확인 필요** — 근거 정책 문서의 `item_ids` 가 비어 있어 RAG 후보일 뿐 (E8-03). 반영 확인은 첫날부터: 체크리스트 5곳 **남음**, 온보딩 페이지 양식 · 규정 페이지는 **확인 필요** (원본과 수정 기록이 없어 대조할 수 없음 — 고칠 사람 확인) | 새 항목 2개, 기한 미정 → **확인 필요** |
| 11-19 | 양식 v3.2 | 체크리스트 5곳 판 차이로 **확정 · 반영됨** (새 항목은 원본에서 ON-30 · ON-32 로 찾음) · 온보딩 페이지 양식 · 규정 페이지는 판정 · 반영 모두 **확인 필요** (후보 · 원본을 볼 수 없음) | ON-30 · ON-32 체크리스트에 생김, 기한 11-25 → **반영됨** |
| 11-23 | 양식 v3.2 | 11-19 와 같다 | 반영됨. ON-32 회신은 아직 없음 → 온보딩 상태 화면 |

원본을 볼 수 없는 곳은 「남음」으로 짐작하지 않는다. 규정 페이지가 11-23 에도 아직 옮겨지지 않았다는 사실(보충 13 2-2 · 데이터팩 04 4절 「남은 문제」)은 11-23 시점 기록이라 엔진 출력에 쓰면 사후 정보다 — 채점 정답(E8-08)과 화면 설명에서만 쓴다.

```json
{"schema_version": "1.0", "as_of": "2026-11-18T18:00:00+09:00", "runner": "sample",
 "knowledge_version": "onboarding-checklist v3.1 · ai-security-guide 2026-11-18",
 "signals": [{"signal_id": "05#8-08-1", "channel": "gmail", "kind": "received", "title": "전사 보안 수칙 공지",
              "knowledge": {"doc_id": "ai-security-guide", "version": "2026-11-18", "…": "…"},
              "judgement": "확정", "reason": null, "…": "…"}],
 "proposals": [{"proposal_id": "onboarding-checklist@ai-security-guide@2026-11-18/new-1/add", "op": "add",
                "target": {"doc_id": "onboarding-checklist", "version": "v3.1", "item_id": null,
                           "section": "첫날 오전 · 공통", "owner": "인사 담당자", "…": "…"},
                "current": null, "proposed": "새 항목 · 담당 인사 (+입사자) · D+0: 공통 오리엔테이션에서 보안 수칙 · AI 사용 기준 안내",
                "check": {"method": "new_item", "keywords": ["보안 수칙", "AI 사용"], "…": "…"},
                "quote": "회사가 승인하지 않은 AI · 외부 도구에 회사 정보를 넣지 않는다",
                "judgement": "확인 필요",
                "reason": "근거 정책 문서 ai-security-guide 의 item_ids 가 비어 있어 RAG 후보일 뿐 (대상 항목 메타데이터 없음) — 담당자 확인",
                "retro": [{"case_id": "E-15", "name": "채다온", "item_id": null, "due": null, "status": "확인 필요",
                           "reason": "새 항목이라 소급 기한 규칙이 없음 — 담당자가 기한을 정해야 함", "…": "…"}],
                "reflection": {"status": "남음", "checked_on": "2026-11-18", "observed_version": "v3.1",
                               "new_item_id": null, "reason": null, "decision": null, "…": "…"},
                "…": "…"}],
 "summary": {"signals": 1, "judgement": {"확정": 0, "확인 필요": 7},
             "reflection": {"반영됨": 0, "남음": 5, "반영하지 않음": 0, "확인 필요": 2},
             "retro": {"반영됨": 0, "남음": 0, "확인 필요": 2}}}
```

샘플은 반영 확인 기준이 실제 데이터팩에서 맞는지까지 맞췄다: 11-19 양식 v3.2 에서 ON-24 비고 · ON-46 항목 · 안내 문서 · ON-47 비고가 `field_contains` 로, ON-30 · ON-32 가 `new_item` 핵심어로 찾아진다. 「반영하지 않음」 · 「확인 필요」는 테스트가 샘플을 바꿔 검사한다.

## 10. 실행 상태 `RunStatusView` — 워크플로 실행 조회 (E13-02 #19)

LangGraph 워크플로 실행 하나의 공개 요약이다. 모델 `recon.output.RunStatusView`, 스키마 `schemas/workflow_run.schema.json`, 샘플 `docs/samples/workflow_run.sample.json`. 지금은 `recon.workflow.runs.get_run_status` · `start_run` · `resume_run` 의 반환 값이고, API 응답으로 내보내는 것은 E13-06 #31 이다. 파일로 쓰지 않는다.

| 필드 | 값 |
|---|---|
| `contract_version` | `"run-status.v1"` |
| `run_id` | 서버가 만든 `run-<32자 hex>` |
| `mode` | `evaluation` (운영 모드는 E13-05 · 06) |
| `as_of` · `signal_ref` | 실행 요청의 기준 시각(KST) · 신호 참조 |
| `lifecycle` | `running` · `completed` · `failed` — 아래 |
| `analysis` · `reason` | 분석 결과 종류 · 사유 코드 (ADR-011 「E13-01 확정」 매핑표). `lifecycle` 과 따로 본다 |
| `steps[]` | `{node, status(ok · stopped · failed), reason}` 코드만 |
| `proposal_ids` | 만든 제안 ID (정렬) — 제안 본문은 여기 없다 |
| `graph_version` · `state_schema_version` · `rules_version` · `knowledge_version` · `prompt_version` | 이 실행이 고정한 판 |
| `created_at` · `updated_at` | DB 시각 |

- `lifecycle` 은 **실행의 생명주기**다. `completed` 는 「실행이 끝났다」이지 분석 성공이 아니다(`analysis` 를 본다). `failed` 는 업무 실패 코드(수집 · 권한 · 정책 · 계약) 또는 기술 실패 코드(`node_failed` 노드 예외, `checkpoint_write_refused` 저장 경계 거부)로 끝난 실행이다. 재개가 영구 거부(`checkpoint_invalid` · `resume_version_incompatible` · `resume_context_mismatch`)된 run 을 사람이 승인해 종료하면 그 코드가 `reason` 인 `failed` 다(docs/12 14-5). 자동으로 바뀌지 않는다. `running` 은 **실행 중과 중단 뒤 재개 대기를 함께** 뜻한다 — 프로세스 종료 · DB 끊김 같은 인프라 중단은 `failed` 로 바꾸지 않고 재개 대상으로 남긴다. 둘을 나누는 worker 상태는 E13-05
- 담지 않는 것: `thread_id` · `checkpoint_id` · 요청자 · 원문 · 초안 문구 · 예외 메시지 · 검토 결정 · 반영 상태 · 업무 완료 여부. 업무 상태(`Status` · `judgement` · `reflection.status`)를 대신하지 않는다
- 종료된 실행의 요약은 실행 등록 행에 남아 **체크포인트를 정리한 뒤에도 같은 값**으로 조회된다(docs/12 14-4). `running` 실행만 최신 체크포인트에서 단계를 읽고, 체크포인트가 손상됐으면 `reason = checkpoint_invalid` 로 보인다
- 조회도 재개처럼 매번 현재 권한 · 수집 / 지식 정책 · KMS 권한 동기화(DB 등록 지식판 대조 포함) · 운영 멈춤을 다시 확인하고, 하나라도 실패하면 요약 없이 거부한다(종료 run 포함). 그래프 / 상태 스키마 판과 등록 입력 digest 는 재개 가능성 검사라 `running` run 에만 대조한다 — 종료 run 은 등록 행의 요약을 돌려주므로 판이 바뀌었거나 입력 불일치로 종료된 run 도 조회된다. 다만 그 실행에 쓴 지식판(등록 때 기록, 체크포인트 정리와 무관)이 지금 철회됐거나 접근 범위가 좁아졌거나 현재 파일 승인 목록에서 빠졌으면(DB 동기화 전 포함) 종료 run 이라도 `knowledge_unapproved` 로 거부한다
- 없는 run 과 권한 없는 run 은 같은 결과(`run_not_found`)다. 조회는 DB 에 쓰지 않는다
- 재개 거부 코드와 「새 실행 필요」 여부는 ADR-011 「E13-02 확정」 · docs/12 14-3. HTTP 매핑은 E13-06

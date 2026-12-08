# data/ — 로컬 전용

이 폴더의 파일은 **커밋되지 않습니다** (public 레포 · `.gitignore` · pre-commit 훅). 각자 데이터팩을 받아 아래처럼 넣고 스크립트로 나머지를 만듭니다.

## raw/ — 데이터팩 원본 (읽기 전용)

데이터팩 폴더 구조를 그대로 둡니다.

```
data/raw/
├─ 00_공통/
│  ├─ 01_기준표.md
│  ├─ 02_조직도.md
│  ├─ 03_*.md                     노션 인사 구조 지도
│  └─ 05_AI_사용_보안_가이드.md
└─ 02_온보딩/
   ├─ 01_노션DB_구조.md
   ├─ 02_온보딩_체크리스트_양식.md
   ├─ 03_온보딩_체크리스트_예시_채다온.md   ← 정답 원본
   ├─ 04_온보딩_체크리스트_변경기록.md
   ├─ 05_*.md                     채다온 업무 처리 흐름 ← 리플레이 입력 원본
   ├─ 06_입사_안내메일.md
   ├─ 07_입사서류_목록_폴더구조.md
   └─ 08_첫주_캘린더_요청문구.md
```

## mock_normal/ — 정상 온보딩 비교 케이스 (E1-06)

```bash
python scripts/build_normal_case.py                                  # 원본 필요 없음 (규칙에서 합성)
python -m eval.replay --mock data/mock_normal --out out/replay/normal
```

합성 가명 하윤슬(콘텐츠팀 · 경력 · 노트북 · 10-05 입사, 양식 v3.1 → 11-19 v3.2). 막힘 없이 모든 항목이 기한 날 끝나고 담당자가 그날 체크한다. 흔적은 `rules/evidence_rules.yaml` 증거 조건에서 바로 만들고 엔진 증거 매칭으로 기한 안 완료를 확인한 뒤 쓴다 — 엔진 성능 측정이 아니라 채다온과 나란히 볼 기준선이다. 파일 형식은 `mock/` 과 같고 `distractors.jsonl` 은 빈 파일이다. `--mock` 을 바꾸면 `--out` 이 필수다(채다온 측정 폴더를 덮지 않음).

## mock/ — 리플레이 입력 (E1)

```bash
python scripts/build_mock_events.py     # 03 · 05 원본 필요
```

| 파일 | 내용 | 엔진 입력? |
|---|---|---|
| `cases.json` | 케이스 (03 1절에서 파싱) | 예 |
| `events.jsonl` | 05 파싱 + 보충 이벤트. 정답 라벨 없음 | 예 |
| `distractors.jsonl` | 헷갈리는 가짜 이벤트 (M5 오탐 측정) | 예 (events 와 섞어서) |
| `checklist.jsonl` | 원래 체크박스가 체크된 날 | 예 |
| `labels.jsonl` | 이벤트 ref → 관련 항목 ID | **아니요.** 평가 · 디버깅 전용 |
| `unobservable.jsonl` | 흔적이 남지 않는 05 줄과 이유 · 개인 메시지(S4) | 아니요. 한계 보고용 |
| `blocked_dm.jsonl` | 챗 개인 메시지. 수집 · 매핑 차단 검증용 fixture (docs/04 S4) | **아니요.** 수집기가 읽지 않는다 |
| `decisions.jsonl` | 「반영하지 않음」 결정 (docs/07 9절 `Decision`). 손으로 쓴다, 없으면 결정 없음 | 예 (E8-06 반영 확인) |

스키마는 `docs/05_evaluation.md` 1절.

## knowledge/ — 시점별 지식 (E8-10)

```bash
python scripts/build_knowledge.py       # 02 양식 CSV · 04 변경기록 · 00/05 가이드 필요
```

| 파일 | 문서 ID · 판 | 원본 |
|---|---|---|
| `onboarding-checklist_v3.md` · `_v3.1.md` · `_v3.2.md` | `onboarding-checklist` v3 · v3.1 · v3.2 | 02 양식(v3.2) + 04 2절로 이전 판 복원 |
| `ai-security-guide_2026-11-18.md` | `ai-security-guide` 2026-11-18 | 00/05 1부 (11-18 공지 요지) |
| `ga-procedure_2026-08-27.md` | `ga-procedure` 2026-08-27 | 04 3절 「무엇이 바뀌었나」 |

문서 ID · 판 · 적용일은 `docs/08_integration.md` 6절. 형식은 E3-07 로더(`src/recon/knowledge.py`). 정책 · 절차 문서에는 영향 항목(`item_ids`)을 적지 않는다.

v3 · v3.1 본문은 04 변경기록의 「변경 전」 요약으로 복원한 것이라 원래 행 전체가 아니다. 04 는 E8-08 채점 기준과 같은 출처이므로 반영 확인 채점은 순환 평가가 된다.

## ground_truth/ — 정답 (E1-05)

```bash
python scripts/build_ground_truth.py    # → ground_truth/chae_daon_2026-11-23.csv
```

## E15-02 확장 정답 (로컬)

데이터가 있는 저장소 checkout 루트에서 실행한다. 입력은 해당 checkout의 `data/`·`out/`, 생성물은 Git에서 제외된 `out/`·`data/ground_truth/e1502/`·`data/mock_synth/`로 제한한다. 원본 `data/raw/`와 승인된 `data/ground_truth/e1502/synth_cases.yaml`은 읽기만 한다.

환경 변수는 사용하는 셸에서 한 번 설정한다. 이후 명령은 모든 OS에서 같다.

- macOS/Linux: `export PYTHONPATH=src:.`
- Windows PowerShell: `$env:PYTHONPATH="src;."`
- Windows cmd: `set PYTHONPATH=src;.`

```text
python -m scripts.build_corpus_manifest --raw-dir "data/raw" --kb-dir "data/knowledge" --out "out/eval/e1502/corpus.json"
python -m scripts.build_expanded_truth --spec "data/ground_truth/e1502/synth_cases.yaml" --changelog "data/raw/02_온보딩/04_온보딩_체크리스트_변경기록.md" --supplement "data/raw/보충/13_정보변경_함께고칠_문서.md" --original-cases "data/mock/cases.json" --out-dir "out/eval/e1502/truth"
python -m eval.expanded_score --freeze-holdout --truth "out/eval/e1502/truth/holdout_truth.json" --holdout-input "out/eval/e1502/mock_synth/holdout"
python -m scripts.build_synth_cases --spec "data/ground_truth/e1502/synth_cases.yaml" --original-events "data/mock/events.jsonl" --signal-refs "05#8-08-1" --split dev --out-dir "out/eval/e1502/mock_synth_with_signal"
python -m scripts.run_synth_replay --mapper cached --drafter cached --split dev --knowledge "data/knowledge" --data-root "data" --mock-root "out/eval/e1502/mock_synth_with_signal" --out "out/eval/e1502/runs"
python -m eval.expanded_score --truth "out/eval/e1502/truth/dev_truth.json" --runs "out/eval/e1502/runs_dev.json" --split dev --day 2026-11-18 --out "out/eval/e1502/dev_score_2026-11-18.json"
python -m eval.expanded_score --truth "out/eval/e1502/truth/expanded_truth.json" --runs "out/eval/e1502/original_runs.json" --split original --day 2026-11-18 --out "out/eval/e1502/original_score_2026-11-18.json"
python -m eval.location_retrieval_eval --corpus "out/eval/e1502/corpus.json" --truth "out/eval/e1502/truth/location_truth.json" --as-of 2026-11-18 --out "out/eval/e1502/retrieval_day0.json"
```

승인한 원본 신호 ref만 복사하며 개인 이벤트·DM은 거부한다. 위 ref는 v3.2 신호이고 v3.1은 판 관측만 평가한다. 합성 입력은 `dev/<case_id>/`별로 분리하며 정답 라벨을 넣지 않는다. 리플레이는 전체 기간·cached 전용이다. `--mock-root`는 split의 상위 폴더 또는 해당 split 폴더이며 split과 경로가 어긋나면 거부한다. holdout 경로는 대소문자와 무관하게 검사하며 `--allow-holdout`이 필수다. 성공은 `--out` 상위의 `runs_dev.json` / `runs_holdout.json`에 split별로 병합한다. `--case-ids` 부분 재실행은 선택하지 않은 성공을 보존하고 같은 케이스의 성공 경로는 교체한다. 이번 실패 케이스는 이전 항목도 제외하고 `<split>_replay_attempts.json`에 남긴다. 독립 비교 실행은 별도 `--out`을 쓴다. 성공 실행 폴더의 `replay_inputs.json`은 실제 케이스 입력의 상대 경로·SHA-256을 기록하는 평가 전용 사이드카다(제품 계약 아님). 실행 중 입력이 바뀌면 실패 처리한다. 저장 응답이 없거나 `run.json`에 limits가 있으면 측정으로 해석하지 않는다.

채점은 `python -m eval.expanded_score`, 검색 평가는 `python -m eval.location_retrieval_eval`의 `--help`를 참고한다. 원본·합성·split별 결과와 분모를 합치지 않는다. dev 정답은 `truth/dev_truth.json`이며 holdout은 기본 거부한다. 별도 승인 없이 holdout을 실행·채점하지 않는다.

동결 명령은 이미 승인된 holdout 정답·입력 산출물의 해시만 `data/ground_truth/e1502/holdout_manifest.json`에 최초 고정하고 접근을 감사 기록에 남긴다. 라벨 파싱·채점은 하지 않으며 변경된 내용으로 재고정하지 않는다. holdout 채점은 실행 사이드카가 없거나 고정 입력과 다르면 정답을 열기 전에 거부하고 감사 기록에 남긴다. 기존 dev 실행은 다시 돌리지 않으며 사이드카가 있으면 메타데이터에 기록한다. 모든 split에서 고정된 holdout 정답·입력·매니페스트·기본 감사 경로와 겹치는 출력도 거부한다. 구성·해시는 로컬 전용이다.

11-23 평가는 위 채점 명령의 날짜·출력 파일명을 바꿔 별도로 실행한다. `SCORED`는 기능 수치 계산 여부이며 `official_eligible`과 불가 사유를 함께 확인한다. E15-02는 전체 기간 실행의 날짜 스냅샷도 측정한다. drafter가 켜져 있고 채점일이 실행 목록에 있으며 시작일~채점일 날짜·해당 케이스 결과가 빠짐없어야 한다. run.json·전체 기간·케이스 누락·캐시 미스·limits가 있으면 MVP 합격 판단에 쓰지 않는다. 결과의 `scored_day`와 `run_last_day`를 함께 확인한다. v1 freshness_score의 마지막 날 기준은 유지한다. 검색 보고서는 전체 정답 Recall, 모든 판의 문서·앵커 존재 기준 Recall, 채점일 유효 판만의 `as_of_retrievable_recall`을 분리한다. VM-02a 분모·합격선은 유지한다.

검색은 원본 파일명 메타데이터만 사용하므로 후보·순위가 과소 추정되고 관측일 미상은 누수 미검증이다. 합성 위치 지표는 의도된 N/A이며 퇴사·입사 포기 등은 기존 엔진의 표현 한계가 있다. 한계 상세와 지표 해석은 [평가 문서 8절](../docs/05_evaluation.md#8-확장-정답--검색-평가-e15-02-2026-12-08)을 따른다.

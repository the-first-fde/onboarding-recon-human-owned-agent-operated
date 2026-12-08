# CLAUDE.md — 이 레포에서 Claude Code가 지킬 규칙

이 레포는 **온보딩 대사(reconciliation) 에이전트**(파파라치 에이전트)입니다. 체크박스 대신 메일 · 챗 스페이스 · 캘린더 · 노션 · 드라이브의 흔적으로 온보딩 항목(ON-01~56) 상태를 판정합니다. 2차 인터뷰(11-30) 뒤 중심은 **자료 최신화 대사**입니다 — 바뀐 규칙의 영향 위치 · 소급 대상을 찾아 초안을 내고 반영을 확인합니다 (ADR-006 · ADR-007 · v1 BACKLOG E8).

작업 전에 읽을 것: `docs/09_requirements_v2.md` → `docs/02_status_model.md` → `conventions/agent_authoring.md`. 모듈이 만나는 곳(이벤트 · 규칙 · 출력)을 건드리면 `docs/07_output_contract.md` · `docs/08_integration.md` 도.

## 절대 규칙

1. **`data/raw/` 는 고치지 않는다.** 데이터팩 원본이다. (`.claude/hooks/guard_paths.py` 가 막는다)
2. **데이터 파일을 커밋하지 않는다.** `data/raw` · `data/mock` · `data/ground_truth` · `out/` 은 로컬 전용이다. public 레포다.
3. **판정은 코드가 한다.** 기한 계산 · 상태 판정 · 최신화 판정(고쳐야 하는가, 누가 소급 대상인가)을 LLM에 맡기지 않는다. LLM은 ① `src/recon/mapper.py` 에서 "자유 문장 → 항목 ID 연결", ② 바뀐 지식과 관련된 문서 · 문단 후보 찾기(RAG)와 수정 초안 문구만 한다 (ADR-004 · ADR-007).
4. **LLM 출력은 스키마로 검증한다.** `MappingResult` (src/recon/models.py) 를 통과하지 못한 출력은 버린다.
5. **근거 없는 상태 변경은 없다.** 모든 상태 제안에는 `evidence_ref` (메일 ID · 일정 ID · 노션 행 ID · 파일 경로) 가 붙어야 한다.
6. **개인정보 칸은 읽지 않는다.** 허용 목록은 `docs/04_security.md` 2절. 목록 밖 속성을 읽는 코드를 만들지 않는다.
7. **보내지 않는다.** 메일 · 챗 발송 코드를 만들지 않는다. 확인 문구는 초안 파일로만 낸다. 원래 체크리스트 쓰기는 승인 경로(`docs/02_status_model.md` 4절)로만. 노션 원본 문서(체크리스트 양식 · 안내 문서 · 규정 · 입사자 페이지)에는 쓰지 않는다. 수정 초안을 내고 다음 실행에서 반영을 확인한다 (ADR-006).
8. **출력은 계약 모델로만 쓴다.** `status.json` 등은 `src/recon/output.py` 모델 → `write_json` 으로만 만든다. 모델을 바꾸면 `python scripts/export_schemas.py` 를 돌리고 07 문서와 샘플을 같은 PR에서 고친다.
9. **화면은 판정하지 않는다.** 화면 코드(`ui/`, v2 React)는 판정 · 집계 · 검증을 하지 않고, 노션 · 시트에 쓰지 않는다. 화면이 보내는 쓰기는 사람의 검토 결정, 실행 · 재실행 요청, 승인된 내부 업무 설정 변경(허용된 기한 · 담당 · 조건, 서버 검사 · 사람 승인 · 버전 기록)뿐이며 API 로만 보낸다. 접근 통제 · 보안 정책 · 프롬프트 · 코드는 화면으로 바꿀 수 없다 (ADR-005 · ADR-009).

## 작업 방식

- 이슈 ID(`E12-02` 등)가 있는 작업만 한다. v2(E9~) 작업 기준은 GitHub Issues 이고, 없으면 이슈를 먼저 만든다. v1(E0~E8) 이력은 v1 레포의 `backlog/BACKLOG.md` 다 (README 「v1 이력 문서」).
- 작업 절차 · DoR · DoD · 독립 리뷰는 `conventions/development_principles.md`.
- 브랜치 · 커밋 규칙은 `conventions/git_workflow.md`.
- 새 폴더를 만들기 전에 `conventions/directory_rules.md` 를 고친다.
- 문서는 한국어, 코드 · 식별자 · 커밋 접두어는 영어.
- 날짜는 `YYYY-MM-DD`, 시간대는 KST(+09:00).

## 용어 (v1 개요 5절 원문은 README 「v1 이력 문서」)

- **증거(evidence)**: 항목이 끝났음을 보여 주는 흔적 하나. 채널 · 참조 ID · 시각을 가진다.
- **체크 제안**: 증거는 있는데 체크박스가 비어 있는 상태. 데이터팩의 「다시 확인 후 완료」를 미리 잡은 것.
- **케이스**: 입사자 한 명. 키는 입사자 DB 행 ID.
- **리플레이**: 데이터팩의 날짜순 기록을 하루씩 흘려 에이전트를 돌리는 평가 방식.

## 명령

```bash
pytest                                  # 테스트
python scripts/build_ground_truth.py    # 정답 CSV 생성
python scripts/pii_scan.py --all        # 저장소 전체 개인정보 패턴 검사
```

## 스킬

- `.claude/skills/add-evidence-rule` — 항목 ID를 받아 YAML 규칙과 테스트를 만든다.
- `.claude/skills/run-replay` — 리플레이를 돌리고 정답과 비교한다.

---
name: run-replay
description: 채다온 리플레이를 돌리고 정답과 비교해 지표 M1~M5를 보고한다. "리플레이 돌려 줘", "채점해 줘", "지금 몇 점이야"에 쓴다.
---

# 리플레이 · 채점

## 순서

1. 정답 CSV가 없으면 만든다: `python scripts/build_ground_truth.py` (56행 · 03 요약과 개수 일치 확인)
2. 리플레이: `python -m eval.replay --allow-replay-assumptions --mapper cached --drafter cached` (엔진, 전체 기간) · 비교용 `python -m eval.replay --allow-replay-assumptions --runner baseline`. 결과는 `out/replay/<runner>/` (캐시 조건은 docs/05 6절)
3. 채점: `python -m eval.score --compare out/replay/baseline` (정답 CSV · 라벨은 기본 경로)
4. `out/score.md` 를 읽고 아래 형식으로 보고한다. 맨 위에 「기능 검증용」이 있으면 측정값이 아니다 — 이유(부분 기간 · 케이스 · 시각 · 판정기 · 실행 제한)를 먼저 말한다. 기준 실측은 docs/05 3절.

## 보고 형식

```
M1 상태 일치  자동 37: __/37 · 전체: __/56
M2 완료일 일치  __/__
M3 선행일  관측 불가 3건 (ON-15 흔적 없음 · ON-24 · ON-38 개인 메시지 S4) — 값이 나오면 오류 신호
M4 체크박스 오류일  __ 항목·일
M5 오탐  __건
기준선(체크박스만)  M1 __/56 · 자동 __/37
틀린 항목: ON-xx (정답 ○○ / 판정 ○○ — 원인 한 줄)
```

## 주의

- 틀린 항목을 고칠 때 정답 CSV나 `data/raw` 를 고치지 않는다. 규칙(`rules/`) 이나 엔진(`src/`)을 고친다.
- 결과 파일(`out/`)은 커밋하지 않는다.
- 합성 회신 · 합성 DM 은 기능 검증용이다. 채점 수치에 섞지 않는다 (docs/05 3절 「기능 검증과 실제 평가」). 관측 불가 사례 표는 보고에 그대로 붙인다.

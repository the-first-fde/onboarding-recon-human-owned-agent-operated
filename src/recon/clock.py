"""날짜 기준 한 곳. 판정 · 출력의 「그날」은 언제나 KST(+09:00) 날짜다 (CLAUDE.md 작업 방식 · docs/07 5절).

`as_of.date()` 는 as_of 자체 시간대의 날짜라, UTC 로 들어온 KST 00~09시는 전날이 된다 (#62 리뷰).
날짜를 뽑을 때는 kst_date() 만 쓴다.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

KST = timezone(timedelta(hours=9))
DAILY_AT = time(18)


def daily_cutoff(day: date) -> datetime:
    """Return the KST daily cutoff for a date; reject datetime values."""
    if type(day) is not date:
        raise TypeError("date required")
    return datetime.combine(day, DAILY_AT, KST)


def kst_date(ts: datetime) -> date:
    """시각 → KST 날짜. 시간대가 없는 시각은 어느 날인지 모르므로 받지 않는다."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("시간대가 없는 시각은 날짜로 바꾸지 않는다 (+09:00 을 붙여 주세요)")
    return ts.astimezone(KST).date()


def aware(value: datetime) -> datetime:
    """Validate an actual timestamp and normalize it to KST."""
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('timezone-aware timestamp required')
    return value.astimezone(KST)


def template_version_on(case, day: date) -> str:
    """Select the case's applicable template, including the first-history boundary."""
    history = sorted(case.template_history, key=lambda entry: entry['from'])
    current = history[0]['version'] if history else case.template_version
    for entry in history:
        if date.fromisoformat(entry['from']) <= day:
            current = entry['version']
    return current

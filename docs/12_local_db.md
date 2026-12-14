# 12. 로컬 PostgreSQL · pgvector 개발 환경

> 상태: v2 현행 · E11-01 #14 (2026-12-10) · 역할 분리 E11-06 #68 (2026-12-11). 결정 근거는 [ADR-010](decisions/ADR-010-postgres-pgvector.md), 버전은 [10_technology_stack.md](10_technology_stack.md) 2절.

이 문서는 v2 의 DB 기반(PostgreSQL 18 + pgvector 0.8.7, 로컬 Docker 컨테이너 하나)을 띄우고 확인 · 복구하는 방법이다. 지금은 **환경과 연결 확인만** 있다. 테이블 · 마이그레이션 · 지식 가져오기는 E11-02 #18, LangGraph 체크포인터는 E13-02 #19 가 만든다.

## 1. DB 없이 도는 경로

기존 파일 기반 엔진(리플레이 · 채점 · API · 뷰어)은 DB 도 Docker 도 쓰지 않는다. README 「빠른 시작」 그대로 `pip install -e ".[dev]"` 만으로 돈다. `import recon` 과 기존 모듈은 SQLAlchemy · psycopg 를 불러오지 않고 DB 에 연결하지 않는다 (테스트 `tests/test_db_settings.py` 가 확인).

## 2. 사전 설치

| 무엇 | macOS · Windows | Linux |
|---|---|---|
| Docker | Docker Desktop (Windows 는 WSL 2 백엔드, Linux 컨테이너 모드) | Docker Engine + Compose 플러그인 |
| Compose | `docker compose` (v2 이상, `--wait` 지원) | 같음 |
| Python | 3.12 | 3.12 |
| DB 패키지 | `pip install -e ".[db]"` (SQLAlchemy 2.1.10 · alembic 1.20.1 · `psycopg[binary]` 3.3.9 · pgvector 0.5.1) | 같음 |

`psycopg[binary]` 는 libpq 를 휠에 담아 세 OS 모두 따로 설치할 것이 없다.

## 3. 설정 (환경 변수)

설정은 환경 변수로만 한다 (기존 `ANTHROPIC_API_KEY` · `RECON_*` 와 같은 방식). 저장소 루트의 `.env.example` 을 `.env` 로 복사하고 **모든 `change-me-*` 값을 바꾼다**. `.env` 는 커밋되지 않는다 (`.gitignore` · pre-commit 이 막는다).

| 변수 | 쓰는 곳 | 뜻 |
|---|---|---|
| `POSTGRES_PASSWORD` | compose | 관리 역할 비밀번호. 없으면 compose 가 기동을 거부한다 |
| `POSTGRES_USER` · `POSTGRES_DB` | compose | 관리 역할 · 관리 DB (기본 `postgres`) |
| `RECON_DB_PORT` | compose | 호스트 쪽 포트. `127.0.0.1` 에만 연다 (기본 5432) |
| `RECON_DB_ADMIN_URL` | `scripts/db_env.py bootstrap` | 관리 역할 접속 주소. 초기화에만 쓴다 |
| `RECON_DB_APP_PASSWORD` | `bootstrap` | 실행 역할을 **새로 만들 때만** 쓰는 비밀번호. `RECON_DATABASE_URL` 의 비밀번호와 같아야 한다 |
| `RECON_DATABASE_URL` | `recon.db` · `check` · `kms_import` · `kms_consistency` · 이후 #19 · #21 · #24 | 실행 역할 접속 주소 `postgresql+psycopg://recon_app:…@127.0.0.1:<포트>/recon` |
| `RECON_DB_MIGRATION_URL` | `alembic` · `bootstrap`(로그인 확인) | 마이그레이션 역할 접속 주소 `postgresql+psycopg://recon_migrator:…@127.0.0.1:<포트>/recon`. 앱 실행 경로는 이 변수를 읽지 않는다 (13절) |
| `RECON_DB_MIGRATION_PASSWORD` | `bootstrap` | 마이그레이션 역할을 **새로 만들 때만** 쓰는 비밀번호. `RECON_DB_MIGRATION_URL` 의 비밀번호와 같아야 한다 |
| `RECON_DB_APP_ROLE` | `alembic`(0002) · `bootstrap` | 실행 역할 이름(비밀 아님). `RECON_DATABASE_URL` 의 사용자와 같아야 한다. 0002 는 이 역할이 `recon` 스키마 USAGE 를 받은 **유일한** 비소유자 역할이고 DB CONNECT 를 가졌는지 확인한다 — 둘 다 관리 역할(`bootstrap` · 13-2)이 준 것이므로, 다른 LOGIN 역할을 잘못 적으면 권한을 주기 전에 실패한다 |
| `RECON_DB_TESTS` | 통합 테스트 | `1` 일 때만 실 DB 통합 테스트를 돌린다 (4-4절) |

`bootstrap` 은 관리 · 실행 · 마이그레이션 비밀번호가 `change-me` 로 시작하거나 12자 미만이면 거부하고, **세 비밀번호가 서로 같으면 거부한다**(한 역할의 비밀번호로 다른 역할에 접속하지 못하게, 역할마다 따로 만든다). 세 주소는 같은 서버여야 하고, 실행 · 마이그레이션 주소는 같은 DB 를 가리키며, 세 역할 이름은 서로 달라야 한다 (예시 값을 그대로 쓰는 것 방지). 관리 접속 주소의 DB 는 `postgres` 여야 한다 (동시 실행 잠금이 DB 단위라서).

### 3-1. 역할별 환경 파일과 실행기 (#68 리뷰 H-1)

코드가 맞는 주소를 고르는 것과, 실행 프로세스 환경에 상위 역할 자격 증명이 **없는** 것은 별개의 조건이다. 런타임 코드가 침해돼도 환경 변수에서 관리 · 마이그레이션 자격 증명을 얻지 못하게, 역할마다 파일을 나누고 명령마다 그 파일만 넣는다.

| 파일 (예시) | 담는 것 | 쓰는 명령 |
|---|---|---|
| `.env` (`.env.example`) | 위 표 전부 | compose, `bootstrap`, 실 DB 통합 테스트 — 관리 작업만 |
| `.env.migration` | `RECON_DB_MIGRATION_URL` · `RECON_DB_APP_ROLE` | `alembic` |
| `.env.runtime` | `RECON_DATABASE_URL` | `check` · `kms_import` · `kms_consistency` · 이후 런타임(#19 · #21 · #24) |

`.env.migration` · `.env.runtime` 은 `.env.example` 끝의 주석 예시대로 `.env` 와 같은 주소로 만든다(예시 파일을 따로 두지 않는다 — 저장소의 개인정보 경로 검사가 `.env.example` 만 허용한다). 셋 다 커밋되지 않는다(`.gitignore` 의 `.env.*`).

`.env` 를 셸에 불러오지 않는다(`set -a; . ./.env` 금지). 명령은 실행기 `scripts/db_run.py` 로 돌린다. macOS · Linux · Windows PowerShell 모두 같은 명령이다.

```bash
python scripts/db_run.py admin -- python scripts/db_env.py bootstrap
python scripts/db_run.py migration -- python -m alembic upgrade head
python scripts/db_run.py runtime -- python scripts/db_env.py check
python scripts/db_run.py runtime -- python scripts/kms_import.py
```

- 실행기는 부모 환경에서 DB 자격 증명 키(`POSTGRES_PASSWORD` · `RECON_DB_ADMIN_URL` · `RECON_DB_MIGRATION_URL` · `RECON_DB_MIGRATION_PASSWORD` · `RECON_DB_APP_PASSWORD` · `RECON_DATABASE_URL` · `RECON_DB_APP_ROLE` · `PG*`)를 **모두 지우고**, 역할 파일(`admin`=`.env`, `migration`=`.env.migration`, `runtime`=`.env.runtime`, `--env-file <이름>` 으로 바꿀 수 있음)의 허용 키만 넣어 셸 없이 실행한다. `--env-file` 은 현재 작업 디렉터리 바로 아래의, 이름이 `.env` 로 시작하는 일반 파일의 **이름만** 받는다(경로 구분자 · `..` · 심링크 · 디렉터리 거부). 파일은 `KEY=VALUE` 와 `#` 주석만 받고, 허용 밖 키 · 중복 키 · 빈 값은 거부한다. 오류에 값은 넣지 않는다
- 프로세스도 스스로 확인한다: `check` · `kms_import` · `kms_consistency` 는 환경에 관리 · 마이그레이션 키(`POSTGRES_PASSWORD` · `RECON_DB_ADMIN_URL` · `RECON_DB_MIGRATION_URL` · `RECON_DB_MIGRATION_PASSWORD`)나 libpq 자격 증명 키(`PGPASSWORD` · `PGPASSFILE`)가 있으면 `DbConfigError`(종료 코드 2)로 멈춘다. `alembic` 은 관리 키와 libpq 자격 증명 키가 있으면 멈춘다. 키 이름은 대소문자를 가리지 않고 비교한다. 실행기를 쓰지 않고 `.env` 를 불러온 셸에서 돌리면 여기서 걸린다
- 컨테이너 · 서비스로 띄울 때도 같은 원칙이다: 런타임 프로세스에는 `RECON_DATABASE_URL` 만 넘긴다
- **경계의 범위 (#68 리뷰 4차):** 실행기가 주는 것은 **프로세스 환경 변수** 격리다. OS 파일 접근 격리는 아니다. 로컬 개발에서는 `.env` · `.env.migration` · `.env.runtime` 이 같은 저장소에 있고 실행기와 런타임이 같은 OS 사용자로 돌기 때문에, 임의 코드 실행과 파일 접근을 얻은 런타임은 환경 변수에 없어도 다른 역할의 파일을 직접 읽을 수 있다. 이 PR 은 별도 OS 사용자 · 컨테이너 구성을 두지 않는다. 서비스 · 컨테이너 배포 때의 원칙은 13-5

접속 주소 규칙 (`recon.db.DbSettings`, 어기면 `DbConfigError`):

- 스킴은 `postgresql+psycopg`, 호스트는 `127.0.0.1` · `::1` · `localhost` 만. 회사 DB · 관리형 DB · 다른 호스트로는 연결하지 않는다
- 포트 · 사용자 · 비밀번호 · DB 이름을 모두 적는다. 쿼리 문자열(`?host=` · `?hostaddr=` 등) · 여러 호스트 목록은 받지 않는다
- libpq 환경 변수 `PGHOST` · `PGHOSTADDR` · `PGSERVICE` · `PGSERVICEFILE` · `PGOPTIONS` 가 있으면 거부한다 (다른 호스트를 끼워 넣는 우회 차단)
- 이 검사는 설정을 읽을 때 한 번이 아니라 **실제 연결마다** 다시 한다(SQLAlchemy 엔진의 지연 연결 · 풀 재연결, `connect_psycopg()`, `psycopg_conninfo()` 호출). 연결마다 검증한 호스트와 루프백 주소(`hostaddr`)를 명시 매개변수로 고정해 환경 변수보다 앞세우고, 연결 뒤 실제 연결 주소가 루프백인지 확인한다. 아니면 연결을 닫고 `DbConfigError`
- `localhost` 는 연결 시점의 이름 해석 결과가 **모두** 루프백일 때만 받고, 그중 하나(`127.0.0.1` 우선)로 고정한다

## 4. 실행 · 확인 · 종료

### 4-1. 기동과 초기화 · 갱신 · 이전

볼륨 상태에 따라 절차가 다르다. 어느 경우인지 먼저 확인한다 — `bootstrap` 이 `Single-role schema detected` 로 멈추면 C · D, `Application schema revision is not ready` 로 멈추면 B 다.

**A. 새 볼륨 초기화** (버전 표가 아직 없음)

```bash
docker compose up -d --wait                                          # healthy 가 될 때까지 기다린다
python scripts/db_run.py admin -- python scripts/db_env.py bootstrap      # 관리: 세 역할 · DB · 스키마 · 확장 (몇 번 돌려도 같다)
python scripts/db_run.py migration -- python -m alembic upgrade head      # 마이그레이션: 표 · 트리거(0001) · 실행 역할 권한(0002)
python scripts/db_run.py runtime -- python scripts/db_env.py check        # 실행: 버전 · 확장 · 시간대 · 리비전 · 소유자 · 권한 · 벡터 연산
```

**B. 이미 역할이 분리된 볼륨에 새 리비전 적용** (2026-12-11 사람 승인) — `upgrade` → `bootstrap` → `check`

```bash
python scripts/db_run.py migration -- python -m alembic upgrade head
python scripts/db_run.py admin -- python scripts/db_env.py bootstrap
python scripts/db_run.py runtime -- python scripts/db_env.py check
```

`bootstrap` 은 `recon.alembic_version` 이 있으면(한 번이라도 마이그레이션한 DB) 기대 리비전 · 소유자 · 권한 매트릭스까지 검사한다(#68 리뷰 RV-3). 그래서 새 리비전이 들어온 코드로 A 순서를 따르면 `bootstrap` 이 `Application schema revision is not ready` 로 멈춘다 — 바뀐 것은 없으니 B 순서로 다시 한다. 새 볼륨은 버전 표가 없어 이 검사를 건너뛴다.

**C. 기존 단일 역할 볼륨(13절 이전에 만든 볼륨) 이전** — 13-2. 사람이 관리 역할로 실행한다. 자동으로 하지 않는다

**D. 단일 역할 볼륨의 백업을 새 볼륨에 복구** — 전체 백업은 5-1 전체 복구 뒤 13-2(기존 마이그레이션 역할 재사용 경로), 데이터 전용 백업(리비전 0001, 버전 행 포함)은 13-6

`check` 는 스키마 리비전이 기대 리비전(`recon.db.EXPECTED_SCHEMA_REVISION`, 지금 `0002_runtime_grants`)이 아니면 실패한다.

`check` 성공 출력 예: `PostgreSQL 18.7, vector 0.8.7, timezone UTC: OK`. 검사는 트랜잭션 안의 임시 테이블로 하고 롤백하므로 개발 DB 에 흔적을 남기지 않는다.

### 4-2. 상태 보기 · 종료

```bash
docker compose ps                    # 상태 (healthy)
docker compose logs db --tail 50     # 서버 로그
docker compose stop                  # 멈춤 (데이터 유지)
docker compose down                  # 컨테이너 · 네트워크 제거 (볼륨은 유지)
```

compose 프로젝트 이름은 따로 정하지 않으면 **폴더 이름**이다. git worktree 마다 다른 프로젝트 · 다른 볼륨이 생기고, 같은 포트(기본 5432)를 쓰면 둘을 동시에 띄울 수 없다 — `RECON_DB_PORT` 나 `COMPOSE_PROJECT_NAME` 으로 구분한다.

일상 명령에는 `-v` 를 붙이지 않는다. 볼륨(`<프로젝트>_postgres_data`)이 남아 있으면 다음 `up` 에서 데이터가 그대로다.

### 4-3. bootstrap 이 하는 일과 하지 않는 일

| 대상 | 없으면 | 있으면 |
|---|---|---|
| 실행 역할 `recon_app` · 마이그레이션 역할 `recon_migrator` | 둘 다 LOGIN · NOSUPERUSER · NOCREATEDB · NOCREATEROLE · NOREPLICATION · NOBYPASSRLS 로 만든다 | 속성 · 멤버십(직 · 간접, 서로 · 관리 역할과)이 기대와 같은지 **검사만** 한다. 비밀번호를 바꾸지 않는다 |
| 업무 DB `recon` | 관리 역할 소유로 만들고 `PUBLIC` 의 CONNECT · TEMPORARY 를 회수한 뒤 실행 역할에 CONNECT · TEMPORARY, 마이그레이션 역할에 CONNECT 만 준다 | 소유자 · 권한이 기대와 같은지 검사만 한다 |
| 스키마 `recon` | 마이그레이션 역할 소유로 만들고 실행 역할에 USAGE 만 준다 | 소유자 · ACL(소유자 외에는 실행 역할 USAGE 만) · 실행 역할 소유 객체 없음 검사. **실행 역할 소유 스키마(단일 역할 구성)는 고치지 않고** `Single-role schema detected; see docs/12 section 13` 로 멈춘다 |
| `public` 스키마 | — | CREATE 가 `PUBLIC` · 앱 역할에 없는지 검사 |
| 확장 `vector` | `public` 에 만든다 | 버전 0.8.7 · 스키마 검사. `ALTER EXTENSION UPDATE` 는 하지 않는다 |
| 로그인 | — | 마지막에 `RECON_DATABASE_URL` · `RECON_DB_MIGRATION_URL` 로 실제 접속해 본다. 기존 역할 비밀번호와 `.env` 가 다르면 여기서 `DbAuthError` |
| 표 · 칸 · 시퀀스 권한 | — | bootstrap 은 다루지 않는다. 0002 리비전이 주고 `check` 가 검사한다 (13-1) |

- 기존 객체가 기대와 다르면 **고치지 않고** `DbConfigError`(또는 확장은 `DbExtensionError`) 로 멈춘다. 무엇을 바꿀지는 사람이 정한다 (6절)
- 동시에 두 번 실행하면 관리 DB 의 advisory lock 으로 차례로 돈다
- 중간에 끊겨도 다시 실행하면 남은 단계를 이어서 끝낸다
- `DROP` · `TRUNCATE` · 볼륨 삭제 · 강제 초기화 옵션은 없다
- 새 DB 는 임시 이름 `<DB>__bootstrap` 으로 만들어 권한을 맞춘 뒤 마지막에 이름을 바꾼다. 이미 만든 역할은 되돌리지 않는다 — 다음 실행이 검사하고 그대로 쓴다
- 중간에 끊겨 임시 이름 DB 만 남으면, 다음 실행이 **아무것도 바꾸기 전에** 그 DB 가 bootstrap 이 남길 수 있는 상태인지 먼저 검사한다. 이어받는 상태는 셋뿐이다: ① 만든 직후(권한 기본값) ② `PUBLIC` 권한만 회수됨 ③ 앱 역할 권한까지 맞춤. 그 밖에 소유자 · 권한 받는 역할 · DB별 설정 · `public` 스키마 권한이 다르거나 사용자 객체(스키마 · 테이블 · 함수 · 타입 · 확장 · 기본 권한 등)가 하나라도 있으면 권한도 이름도 바꾸지 않고 `DbConfigError` 로 멈춘다
- 권한 회수 · 부여 · 확인은 한 트랜잭션이라 도중에 실패하면 되돌아간다. 이름 변경은 그 뒤에 한다
- 시스템 객체 권한 검사는 PostgreSQL 18 기준이다: `pg_catalog` 등은 초기 권한 기록(`pg_init_privs`)과, `information_schema` 는 18 의 기본값과 비교한다. 시스템 객체의 주석 · 보안 라벨 · 설정 변경과 `information_schema` 권한 축소는 검사하지 않는다
- 알려진 한계: 만든 직후 상태의 임시 DB 는 검사와 `PUBLIC` 권한 회수 사이 짧은 동안 다른 역할도 접속할 수 있다(advisory lock 은 bootstrap 끼리만 막는다). 로컬 루프백 전용 개발 DB 라 받아들이고, 접속해 만든 임시 객체는 세션이 끝나면 사라진다
- 새 DB 는 `template0` · UTF8 로 만든다

### 4-4. 테스트

```bash
python -m pytest tests/test_db_settings.py        # DB 없이 (설정 · 가림 · 루프백 · import 부작용)
```

실 DB 통합 테스트는 **개발 볼륨과 따로** 띄운 프로젝트에서 돌린다. 테스트가 `recon_test_` 접두 역할 · DB 를 만들기 때문이다. 테스트는 접속 DB 이름이 `recon_test`(또는 `recon_test_` 접두)가 아니면 실패한다.

```bash
# 예: 프로젝트 e11test, 포트 55433, 이 셸에서만 쓰는 비밀번호
export COMPOSE_PROJECT_NAME=e11test RECON_DB_PORT=55433 POSTGRES_PASSWORD=<임의값> RECON_DB_APP_PASSWORD=<임의값> RECON_DB_MIGRATION_PASSWORD=<임의값>
export RECON_DB_ADMIN_URL="postgresql+psycopg://postgres:${POSTGRES_PASSWORD}@127.0.0.1:55433/postgres"
export RECON_DATABASE_URL="postgresql+psycopg://recon_app:${RECON_DB_APP_PASSWORD}@127.0.0.1:55433/recon_test"
export RECON_DB_MIGRATION_URL="postgresql+psycopg://recon_migrator:${RECON_DB_MIGRATION_PASSWORD}@127.0.0.1:55433/recon_test"
export RECON_DB_APP_ROLE=recon_app RECON_DB_TESTS=1
# 테스트 전용 역할 파일을 만든다 (커밋 금지, .gitignore 의 .env.*)
printf 'RECON_DB_MIGRATION_URL=%s\nRECON_DB_APP_ROLE=recon_app\n' "$RECON_DB_MIGRATION_URL" > .env.e11test.migration
printf 'RECON_DATABASE_URL=%s\n' "$RECON_DATABASE_URL" > .env.e11test.runtime
docker compose up -d --wait && python scripts/db_env.py bootstrap
python scripts/db_run.py migration --env-file .env.e11test.migration -- python -m alembic upgrade head
python scripts/db_run.py runtime --env-file .env.e11test.runtime -- python scripts/db_env.py check
python -m pytest tests/test_db_integration.py tests/test_db_roles_integration.py tests/test_kms_schema_integration.py tests/test_kms_import_integration.py
docker compose down -v        # 이 테스트 전용 프로젝트(e11test)만 지운다
rm .env.e11test.migration .env.e11test.runtime
```

통합 테스트 프로세스 자체는 격리 객체를 만들고 지우는 관리 작업이라 관리 자격 증명을 가진다. 테스트 안에서 마이그레이션 · 런타임 경로를 부를 때는 그 경로에 맞게 환경 변수를 뺀다.

`RECON_DB_TESTS=1` 이면 연결 실패 · 설정 누락은 skip 이 아니라 실패다. 통합 테스트는 관리 · 앱 주소가 같은 호스트 · 포트인지 확인하고, 자기가 만든 `recon_test_` 객체만 정리한다.

`down -v` 를 써도 되는 프로젝트는 테스트 전용(위 `e11test` 같은 이름)과 CI 의 실행별 프로젝트(`e11ci…`)뿐이다. 개발 프로젝트에는 7절 조건 없이 쓰지 않는다. `export` 한 비밀번호는 셸 기록에 남을 수 있으니 테스트 전용 임의 값을 쓴다.

## 5. 볼륨: 새로 만들기 · 다시 쓰기

- **새 볼륨**: `up` 이 클러스터를 만들고 4-1 A 절차(`bootstrap` → `alembic upgrade head` → `check`, 모두 3-1 실행기)로 초기화한다
- **기존 볼륨**: `up` 뒤 4-1 B 절차(`upgrade` → `bootstrap` → `check`). 이미 기대 리비전이면 `upgrade` 는 바꾸는 것이 없고, `bootstrap` 은 검사만 하고 바꾸지 않는다. 단일 역할 볼륨은 4-1 C · D
- PostgreSQL 18 이미지는 데이터 경로가 `/var/lib/postgresql/18/docker` 라 볼륨을 `/var/lib/postgresql` 에 붙인다. 17 이하 이미지로 만든 볼륨은 쓸 수 없다 (6절)
- 관리 비밀번호(`POSTGRES_PASSWORD`)는 볼륨을 처음 만들 때만 적용된다. 나중에 `.env` 를 바꿔도 기존 볼륨의 비밀번호는 그대로다

### 5-1. 백업 · 복구

백업 파일은 저장소 루트의 `backups/` 에만 둔다. 이 폴더는 Git 에서 제외되고, 커밋 전 검사(`scripts/pii_scan.py`, pre-commit · CI)가 같은 규칙으로 막는다. 저장소는 public 이고 DB 에는 지식 · 검토 결정 · 실행 기록이 들어간다. 자동 복구 스크립트는 두지 않는다 — 복구는 아래 절차대로 사람이 실행한다.

**백업은 두 종류만 만든다.** 종류에 따라 복구 대상의 상태와 절차가 다르다.

| 종류 | 만드는 명령 (관리 역할) | 이름 | 담는 것 | 복구 대상 |
|---|---|---|---|---|
| 전체 DB | `pg_dump -Fc` (사용자 정의 형식) | `<DB>-<YYYY-MM-DD>.dump` | 스키마 · 확장 · 테이블 · 데이터 · 소유자 · 객체 권한 | 새 볼륨에서 `bootstrap` 만 끝난, 업무 데이터가 없는 DB |
| 데이터 전용 | `pg_dump --data-only --exclude-table-data=recon.alembic_version` (일반 SQL 은 `--disable-triggers` 도, 또는 `-Fc`) | `<DB>-<YYYY-MM-DD>.data.dump.sql` · `.data.dump` | 행 데이터만 | 같은 스키마 리비전(#18 마이그레이션)까지 올린, 대상 테이블이 비어 있는 DB |

```bash
mkdir -p backups
docker compose exec -T db pg_dump -U postgres -d recon -Fc > backups/recon-2026-12-10.dump                    # 전체 DB
docker compose exec -T db pg_dump -U postgres -d recon --data-only --disable-triggers --exclude-table-data=recon.alembic_version > backups/recon-2026-12-10.data.dump.sql   # 데이터 전용 (일반 SQL)
docker compose exec -T db pg_dump -U postgres -d recon -Fc --data-only --exclude-table-data=recon.alembic_version > backups/recon-2026-12-10.data.dump                       # 데이터 전용 (사용자 정의 형식)
```

- 전체 DB 백업을 **일반 SQL 로 만들지 않는다.** 일반 SQL 전체 덤프는 `CREATE SCHEMA recon` 을 담고 있어 `bootstrap` 이 만든 스키마와 충돌한다(`schema "recon" already exists`). 아래 오류 중단 옵션을 쓰면 아무것도 적용되지 않고 멈추지만, 복구 수단이 되지 못한다
- 두 백업 모두 역할 · DB 자체 · DB 권한은 담지 않는다. 이것은 `bootstrap` 이 만들고 검사한다
- 데이터 전용 백업에서 `recon.alembic_version` 행은 뺀다. 복구 대상은 이미 같은 리비전까지 마이그레이션돼 그 행이 있으므로, 넣으면 키 중복으로 전체가 롤백된다(2026-12-11 #68 실측). 리비전이 같은지는 `alembic current` 로 따로 확인한다

**전체 DB 복구**

1. 새 볼륨(또는 새 compose 프로젝트)에서 `docker compose up -d --wait` 뒤 4-1 A 의 `bootstrap` 줄만 실행한다(`alembic upgrade` 는 하지 않는다 — 덤프가 표 · 버전 표를 담는다). 세 역할 · DB · 권한 · 스키마 · 확장이 생긴다. 역할 이름은 백업한 DB 와 같아야 한다(덤프의 소유자 · 권한이 역할 이름을 담는다)
2. 그 DB 에 업무 데이터가 없는지 확인한다. 아래 `--clean` 은 덤프에 든 객체를 지우고 다시 만들기 때문에 **데이터가 있는 DB 에 쓰지 않는다**
3. 관리 역할로 한 트랜잭션 · 첫 오류에서 중단하도록 복구한다

   ```bash
   docker compose exec -T db pg_restore -U postgres -d recon --clean --if-exists --single-transaction --exit-on-error < backups/recon-2026-12-10.dump
   ```

   `--single-transaction` 이라 도중에 오류가 나면 전부 롤백되고 일부만 복구된 상태가 남지 않는다. 확장을 지우고 다시 만들고 소유자를 마이그레이션 역할로, 실행 역할 권한을 0002 상태로 돌려야 하므로 관리 역할(superuser)로 실행한다
4. 4-1 B 순서(`upgrade` → `bootstrap` → `check`, 3-1 실행기)로 덤프 리비전을 지금 코드의 기대 리비전까지 올리고 확인한다. 단일 역할 구성(13절 이전 전) 볼륨에서 만든 전체 백업은 실행 역할 소유로 복구되므로 `upgrade` 를 하지 말고 `bootstrap` 부터 돌린다 — `bootstrap` 이 단일 역할 구성으로 멈추면 13-2 이전 절차를 이어서 한다(13-2 가 0002 까지 올린다). 이때 마이그레이션 역할은 1 의 `bootstrap` 이 이미 만들었으므로 13-2 의 3 은 「있는 역할 확인 후 재사용」 경로다. 복구된 소유자 · 권한 · 확장 버전이 기대와 다르면 여기서 `DbConfigError` · `DbExtensionError` 로 멈춘다(고치지 않는다, 6절)

**데이터 전용 복구**

1. 새 볼륨에서 `up` → 4-1 A 의 `bootstrap` 줄 → 같은 마이그레이션 실행기 줄에서 `head` 대신 백업 당시 리비전으로 `alembic upgrade <리비전>`. 대상 테이블이 비어 있어야 한다. 단일 역할 구성 볼륨의 데이터 전용 백업(리비전 0001, 대개 버전 행 포함)은 13-6 절차를 따른다
2. 관리 역할로 한 트랜잭션 · 첫 오류에서 중단

   ```bash
   # 일반 SQL — 컨테이너에 복사해 컨테이너 안 경로로 실행한다(모든 OS 같은 명령). 끝나면 컨테이너 안 사본을 지운다
   docker compose cp backups/recon-2026-12-10.data.dump.sql db:/tmp/restore.data.sql
   docker compose exec -T db psql -U postgres -d recon -v ON_ERROR_STOP=1 --single-transaction -f /tmp/restore.data.sql
   docker compose exec -T db rm -f /tmp/restore.data.sql
   # 사용자 정의 형식
   docker compose exec -T db pg_restore -U postgres -d recon --data-only --disable-triggers --single-transaction --exit-on-error < backups/recon-2026-12-10.data.dump
   ```

   이미 행이 있어 키가 겹치는 등 오류가 나면 전부 롤백된다. `ON_ERROR_STOP=1` 이 없으면 `psql` 은 오류 뒤에도 다음 문장을 실행해 일부만 들어간 상태가 남을 수 있다
3. 4-1 B 순서(`upgrade` → `bootstrap` → `check`)로 기대 리비전까지 올리고 확인한다

- #68 리뷰 반영(2026-12-11) 뒤 13절 이전 코드로 만든 단일 역할 볼륨의 실제 `pg_dump` 로 다시 시험했다: 전체 백업(`-Fc`)을 새 볼륨 `bootstrap` 뒤 `--clean` 복구 → `bootstrap` 이 단일 역할로 멈춤 → 13-2(기존 마이그레이션 역할 재사용) → `kms_consistency` 원본과 같음 · 같은 입력 import `unchanged` · 실행 역할 이력 UPDATE 42501. 데이터 전용 백업(버전 행 포함, `--disable-triggers` 없음, 일반 SQL · `-Fc`)을 13-6 으로 복구 → consistency 같음 · import `unchanged`. 데이터 끝에 오류를 넣으면 버전 행 삭제까지 전부 롤백됨
- #68 역할 분리 구성에서 2026-12-11 PG 18.7 로 다시 시험했다: 전체 복구(`-Fc --clean`) · 데이터 전용 복구(일반 SQL · `-Fc`, 모두 `--disable-triggers`) 뒤 `bootstrap` · `check` 통과, `kms_consistency` 출력(행 수 · digest · 활성 판 · 동기화 상태 · identity 시퀀스)이 원본과 같음, 복구 뒤 실행 역할의 이력 UPDATE 는 42501. 대조 실험: `--disable-triggers` 없이 데이터 전용 복구하면 `recorded_at` 이 덮어써져 digest 가 달라진다
- 위 절차는 2026-12-10 PG 18.7 에서 시험했다(전체 복구 · 데이터 전용 복구 · 일반 SQL 전체 덤프의 충돌 중단 · 중복 키 롤백 · 복구 뒤 `bootstrap` · `check` 통과). KMS 색인 표의 복구는 2026-12-10 #18 에서 시험했다(전체 복구 · `--disable-triggers` 데이터 전용 복구 모두 `kms_consistency` 출력이 원본과 같음). KMS 이력 표가 있는 DB 의 데이터 전용 복구는 12-4 의 추가 옵션을 따른다

**커밋 방지 규칙**

- 커밋이 막히는 것: `backups/` 아래 전부, 어디서든 `*.dump` · `*.backup` · `*.dump.sql` · `*.backup.sql` · `*.pgdump` · `*.sql.gz` · `*.sql.bz2` · `*.sql.xz` · `*.sql.zst`, 디렉터리 형식 데이터 파일 `<숫자>.dat`(+ `.gz` · `.lz4` · `.zst`) · 대형 객체 파일 `blob_<숫자>.dat` · `blobs_<숫자>.toc`, 그리고 이름과 관계없이 **파일 맨 앞**이 백업 형식인 파일 — `pg_dump` · `pg_dumpall` 일반 SQL 헤더(`-- PostgreSQL database dump`, `-- PostgreSQL database cluster dump`, UTF-8 · UTF-16 BOM 포함), 사용자 정의 형식 매직 `PGDMP`(디렉터리 형식 `toc.dat` 포함), tar 형식(첫 멤버 `toc.dat`)
- 막지 않는 것: 맨 앞이 백업 헤더가 아닌 일반 `.sql` (마이그레이션 · 테스트 fixture, 본문 중간에 같은 문구가 있어도 허용)
- 한계: `pg_dump --no-comments` 로 만든 일반 SQL 은 헤더가 없어 내용으로는 구분되지 않는다(일반 SQL fixture 와 같다). 그래서 백업은 반드시 `backups/` 에 위 이름으로 만든다

## 6. 문제 진단 · 복구

| 증상 (`db_env.py` 종료 코드) | 원인 | 조치 |
|---|---|---|
| `POSTGRES_PASSWORD is required` | `.env` 없음 · 값 없음 | 3절대로 `.env` 작성 |
| 포트 사용 중 | 다른 PostgreSQL 이 같은 포트 | `RECON_DB_PORT` 를 바꾸고 접속 주소 포트도 같이 바꾼다 |
| `DbConfigError` (2) — 설정 | 변수 누락 · 루프백 밖 호스트 · 쿼리 문자열 · libpq 환경 변수(연결 직전 설정 포함) · `localhost` 가 루프백 밖으로 해석됨 · 실제 연결 주소가 루프백 아님 · 예시 비밀번호 · 세션 시간대 · `search_path` 불일치 · `db` 그룹 미설치 | 메시지대로 설정을 고친다 |
| `DbConfigError` (2) — 앱 스키마 | `check` 에서 `recon` 스키마가 없거나, 현재 스키마가 `recon` 이 아니거나, 실행 역할에 `recon` USAGE 가 없거나 CREATE 가 있음 | `bootstrap` 재실행. 스키마가 있는데 권한이 다르면 사람이 확인 |
| `DbConfigError` (2) — 리비전 · 권한 | `Application schema revision is not ready`(마이그레이션 안 됨 · 리비전 다름) · `Runtime role privileges differ from the approved matrix`(13-1 매트릭스와 유효 권한이 다름) | 마이그레이션 역할로 `alembic upgrade head`. 권한이 다르면 누가 왜 바꿨는지 확인한 뒤 사람이 회수하거나 `alembic downgrade 0001_kms_schema` → `upgrade head` 로 0002 를 다시 적용 |
| `DbConfigError` (2) — 단일 역할 구성 | `Single-role schema detected; see docs/12 section 13` (실행 역할이 `recon` 스키마 · 객체를 소유) | 13-2 이전 절차. bootstrap 이 대신 이전하지 않는다 |
| `DbConfigError` (2) — 기존 객체 | 역할 속성 · 멤버십 · 소유자 · 권한이 기대와 다름, 또는 남은 `<DB>__bootstrap` 이 이어받을 수 없는 상태(4-3) | 누가 왜 바꿨는지 확인한 뒤 **사람이** `ALTER ROLE` · `REVOKE` 등으로 맞추거나, 데이터가 필요 없으면 7절. bootstrap 이 대신 고치지 않는다 |
| `DbAuthError` (3) | 비밀번호 틀림. 기존 볼륨에서 `.env` 만 바꾼 경우가 흔하다. 판별은 libpq 영어 메시지(`password authentication failed`)에 기댄다 — 서버 · 클라이언트 메시지 언어를 바꾸면 `DbConnectionError` 로 보일 수 있다 | 원래 비밀번호로 되돌리거나, 관리 역할로 `ALTER ROLE … PASSWORD` 를 사람이 실행 |
| `DbConnectionError` (4) | 컨테이너 꺼짐 · 포트 다름 · 아직 healthy 아님 | `docker compose ps` · `logs`, `up -d --wait` |
| `DbExtensionError` (5) | 서버 주 버전 · `vector` 확장 없음 · 확장 버전 불일치 · 벡터 검사 실패 (메시지에 어느 것인지 나온다) | 없으면 `bootstrap` 재실행. 버전이 다르면 이미지 태그 확인 (docs/10) |
| 컨테이너가 바로 죽고 로그에 데이터 디렉토리 · 버전 오류 | 17 이하로 만든 볼륨 · 구 마운트 경로 | 데이터가 필요하면 이전 이미지로 띄워 5-1 의 전체 DB 백업(`-Fc`)을 만든 뒤 새 볼륨에 5-1 절차로 복구. 필요 없으면 7절 |

## 7. 데이터 삭제가 따르는 초기화 (위험)

> **되돌릴 수 없다.** 그 볼륨의 모든 DB · 역할 · 앞으로 #18 · #19 가 넣을 검토 결정 · 실행 기록이 사라진다. 지식은 파일 KMS 가 원본이라 다시 가져올 수 있지만, DB 가 원본인 검토 결정은 먼저 내보내야 한다 (ADR-010 「전환 · 롤백」).

적용 조건: 6절 조치로 풀리지 않고, 볼륨의 데이터가 필요 없음을 사람이 확인했을 때만. 스크립트 · CI · 테스트는 개발 볼륨에 이 명령을 쓰지 않는다.

```bash
docker compose ps                 # 지울 프로젝트 이름 확인 (COMPOSE_PROJECT_NAME)
docker compose down -v            # 컨테이너와 그 프로젝트 볼륨 삭제
```

지우기 **전에** 역할 파일 `.env` · `.env.migration` · `.env.runtime`(3-1)이 있고 값이 맞는지 확인한다. 지운 뒤에는 4-1 A(새 볼륨 초기화)를 처음부터 그대로 실행한다 — `up -d --wait` → `bootstrap` → `alembic upgrade head` → `check`, 모두 3-1 실행기. 명령은 4-1 A 한 곳에서만 관리한다. `bootstrap` 만 하고 `upgrade` 를 빠뜨리면 `check` 가 `Application schema revision is not ready` 로 실패한다.

## 8. 보안

- 포트는 `127.0.0.1` 에만 공개한다. 접속 주소도 루프백만 받는다 (3절)
- 역할은 셋이다 (13절). **관리 역할**(이미지 superuser)은 `bootstrap` · 이전 · 백업 · 복구에만, **마이그레이션 역할**은 `alembic` 과 실패한 import 뒤 운영 멈춤(13-4)에만 쓴다. 앱 · #18 · #19 · #21 · #24 · #27 런타임은 **실행 역할**만 쓴다. 실행 · 마이그레이션 역할은 관리 권한(superuser · createrole · createdb · replication · bypassrls)과 다른 역할 멤버십이 없다
- 접속 경계는 bootstrap 이 관리하는 업무 DB(`recon`)와 테스트 DB(`recon_test`, `recon_test_*`)에 둔다. 새로 만든 DB 는 `PUBLIC` 의 CONNECT 를 회수하므로 앱 역할은 다른 업무 DB 에 접속할 수 없다
- **설계 결정 · 잔여 위험 (2026-12-10 사용자 결정)**: 시스템 DB(`postgres` · `template1`)는 PostgreSQL 기본값대로 `PUBLIC` 에 CONNECT · TEMPORARY 가 있고, 이번에는 바꾸지 않는다(커스텀 `pg_hba.conf` 도 두지 않는다). 그래서 앱 역할은 시스템 DB 에 접속해 카탈로그를 조회하고 세션 임시 객체를 만들 수 있다. 영구 객체는 만들 수 없다(`public` CREATE 없음 · 스키마 생성 불가, 통합 테스트가 확인). 위험을 낮추는 규칙: **시스템 DB 에는 업무 데이터 · 개인정보를 저장하지 않는다**
- 비밀번호 · 비밀번호가 든 접속 주소는 오류 메시지 · `repr` · 로그 · CLI 출력에 나오지 않는다 (`display()` 는 `***` 로 가림, SQLAlchemy `hide_parameters`). 오류 메시지에는 원문 대신 SQLSTATE 코드만 붙는다
- 앱 역할 비밀번호는 평문이 아니라 SCRAM 검증자로 서버에 보내 서버 로그에 평문이 남지 않는다
- 접속 주소는 한 번 검증한 구성요소로 접속 정보를 다시 만든다(문자열을 다시 해석하지 않음). 인코딩하지 않은 `@` 가 둘 이상인 주소는 거부한다 — 비밀번호의 `@` 는 `%40` 으로 쓴다
- 이미지는 태그(`0.8.7-pg18-trixie`)로 고정한다. 다이제스트 고정은 후속 검토 대상이다
- DB 에는 docs/04 허용 목록 안의 지식 · 출력만 넣는다. 데이터팩 원본 · 개인정보 칸은 넣지 않는다. DB 볼륨 · 백업(5-1) · `.env` 는 커밋하지 않는다
- 루프백 제한은 연결마다 다시 확인한다(3절). `psycopg_conninfo()` 문자열을 외부 라이브러리에 넘기면 `hostaddr` 고정은 유지되지만 연결 뒤 실제 주소 확인은 그 라이브러리가 하지 않는다 — 가능하면 `connect_psycopg()` 로 만든 연결을 넘긴다 (11절)

## 9. 시각 처리 기준 (#18 인계)

- 연결 세션 시간대는 UTC 로 고정한다 (연결 옵션 `-c timezone=UTC -c search_path=recon,public` 을 SQLAlchemy 엔진과 `DbSettings.psycopg_conninfo()` 가 함께 쓴다, `check` 가 확인)
- 시각 칸은 `timestamptz` 로 저장한다(저장 기준 UTC). 업무 기준 시점(`as_of`) 해석과 화면 표시는 KST(+09:00)다
- 시간대 없는 시각은 저장하지도 변환하지도 않고 거부한다. 서버 · 세션 시간대에 기대 암묵 변환하는 `timestamp`(without time zone) 칸을 업무 시각에 쓰지 않는다
- `observed_at`(그 판을 처음 관측한 시각, 불변)과 `effective_from/to`(업무상 적용 기간)의 의미는 E10-02 #17 그대로다. 두 조건을 한 질의 조건으로 섞지 않는다 (ADR-010 결정 5)

## 10. CI

`.github/workflows/ci.yml` 의 coverage job(ubuntu)이 같은 `compose.yaml` · 같은 이미지로 DB 를 띄운다.

- 실행마다 따로인 compose 프로젝트 이름 · 포트, 실행마다 새로 만든 비밀번호(로그 마스킹). 저장소 시크릿은 늘지 않는다
- `bootstrap` → `alembic upgrade head`(마이그레이션 역할) → `check` → 통합 테스트(실행 수 0 · skip 이 있으면 실패) → `restart` · `down`/`up` 뒤 sentinel 확인 → 전체 pytest + 커버리지 → SonarCloud
- 마지막에 `if: always()` 로 그 실행의 프로젝트만 `down -v` 한다 (CI 전용 볼륨, 개발 볼륨과 무관)
- Windows job 은 `db` 그룹을 설치하지 않아 DB 없는 경로를 확인한다. Windows 에서 실제 Docker 실행은 CI 로 검증하지 않는다

## 11. 후속 이슈 인계

**E11-02 #18 (스키마 · 마이그레이션 · KMS import)**

- 연결은 `recon.db.load_settings()` · `create_engine()` 을 쓴다. 새 연결 설정을 만들지 않는다
- 테이블은 마이그레이션 역할 소유 `recon` 스키마에 둔다 (#68 이후). 실행 역할은 어디에도 만들 수 없고, 마이그레이션 역할도 `public` 에 만들 수 없으므로 연결 옵션의 `search_path=recon,public` 이 기본 생성 위치를 `recon` 으로 정한다(`vector` 형은 `public` 에서 찾는다). Alembic 은 `version_table_schema="recon"` 을 명시한다. Alembic 골격(`alembic.ini` · 마이그레이션 폴더)과 첫 리비전은 #18 이 만들고 directory_rules 를 같은 PR 에서 고친다
- 실행 역할과 마이그레이션 역할 분리는 #68 에서 끝났다 (13절)
- 시각 칸은 9절. `observed_at` 불변 · 변경 이력 추가 전용은 ADR-010 결정 5 · 9

**E13-02 #19 (Postgres 체크포인터)**

- `langgraph-checkpoint-postgres` 에는 `recon.db.connect_psycopg(settings, autocommit=...)` 로 만든 연결을 넘기는 것을 우선한다(연결마다 환경 변수 재검사 · 루프백 `hostaddr` 고정 · 연결 뒤 실제 주소 확인). 문자열이 꼭 필요하면 `DbSettings.psycopg_conninfo()` (시간대 · `search_path` 옵션 · 루프백 `hostaddr` 포함)를 쓰되, 이때는 연결 뒤 주소 확인이 빠진다. 주소 문자열을 따로 조합하지 않는다. 돌려받는 값은 `repr` 만 가려진다. `str()` · f-string · `%s` 로그 형식은 비밀번호가 든 원문을 그대로 내므로 로그 · 체크포인트 · 오류 메시지에 넣지 않는다. `hostaddr` 는 문자열을 만든 시점에 해석해 고정하므로 오래 보관하지 말고 연결할 때마다 새로 만든다. 연결 뒤 실제 주소 확인은 이 경로에서 빠진다. `psycopg-pool` 은 #19 가 더한다. `setup()` 은 autocommit 연결을 요구할 수 있으니 #19 에서 확인한다
- 체크포인트 테이블 위치와 `setup()` 권한은 13-5 의 역할 분리 계약을 따른다. 체크포인트에 원문 · 개인정보 · 비밀을 넣지 않는다
- **결과 (2026-12-11)**: `connect_psycopg` 연결을 실행 하나에 하나씩 넘긴다(14-2). `setup()` 은 `CREATE INDEX CONCURRENTLY` 때문에 autocommit 이 필요하지만 앱 경로에서 부르지 않는다 — 표는 0003 이 만들고 실행 역할로 부르면 42501 이다. `psycopg-pool` 은 체크포인터의 전이 의존으로만 들어오고 쓰지 않는다

**#18 이 넘기는 계약 (2026-12-11)** — 상세는 12절

- **#21 (임베딩 · 청크)**: 다음을 모두 만족할 때만 본문을 읽어 청크를 만들고 임베딩을 부른다. ① `access_sync_state.status = 'verified'` (행이 없거나 `syncing` · `failed` 면 청크 생성 · 임베딩 호출 금지) ② `knowledge_doc.approval_status = 'approved'` ③ `access_current` 행이 있고 `llm_allowed`. import 가 실패하면 기존 `knowledge_doc` · `access_current` 행이 남아 있을 수 있으므로 ① 을 빼면 안 된다. `knowledge_pending` · `withdrawn` · `code_only` 판은 임베딩하지 않는다. 권한이 낮아지거나 빠지면 기존 임베딩도 검색에서 빠져야 한다(권한은 색인 판에 고정하지 않음, ADR-010 결정 9). #21 테스트 조건: 권한 행이 남아 있어도 상태가 `verified` 가 아니면 외부 임베딩 호출이 0회
  - ① 만으로는 부족한 경우가 있다. `syncing` 기록 자체가 실패한 import 뒤에는 이전 `verified` 가 남는다(12-2 「실패한 import 뒤 운영 보호」). 임베딩 작업은 직전 import 의 정상 완료(종료 코드 0, `imported` · `unchanged`)를 확인한 뒤에만 시작하고, 운영 멈춤 중에는 시작하지 않는다
  - 추가 테스트 조건: 상태 기록에 실패한 import 를 흉내 내어 `verified` 와 `llm_allowed` 를 남긴 경우에도, 그 import 가 실패로 끝났으면 외부 임베딩 호출과 본문 읽기가 0회
- **#24 (DB 검색)**: 12-3 의 순서(① `access_sync_state` verified ② `access_current` inner join ③ 정밀도별 관측 정책 판정 ④ 판정용 적용 기간)와 관측 판정 계약. `access_sync_state` 확인 없이 검색하면 거부되는지 테스트한다
  - 단순 `observed_at <= as_of` 를 SQL 선행 필터로 쓰지 않는다(ADR-010 「보완: 관측 판정」). 테스트 조건: `day` 정밀도의 KST 같은 날 판이 결과에 나온다. `month` 정밀도에서 기준 시점과 관측 달이 같으면 `ObservationAmbiguous` 로 멈춘다. 결과가 `recon.knowledge.is_observable` 과 같다
  - 검색 경로에 운영 멈춤 수단을 둔다. 실패한 import 뒤에는 정상 import 가 끝날 때까지, 상태가 `verified` 여도 검색 · Context Builder 입력 · 본문 읽기를 하지 않는다. 테스트 조건: 이 상태에서 검색 결과와 Context Builder 입력이 0건
- **#68 (역할 분리)**: 끝났다 — 실패한 import 뒤 DB 쪽 멈춤 절차 · 권한 범위는 13-4
- **#27 (사람 승인)**: `pending` · `rejected` · `revoked` 와 그 승인 출처를 쓴다. import 는 이 값들을 바꾸지 않고 `approved` ↔ `withdrawn` 만 바꾼다. 파일 KMS 판의 승인 근거는 승인 목록(PR 리뷰)이며, #27 이 다른 출처를 더하면 출처 종류 CHECK 와 이 계약을 함께 고친다

**공통**: 통합 테스트는 `RECON_DB_TESTS=1` 과 테스트 DB 이름 검사(`recon_test` · `recon_test_*`)를 재사용한다.

## 12. KMS 색인 (E11-02 #18, ADR-010 · ADR-012)

파일 KMS(`data/knowledge`)가 원본이고 DB 는 그 색인이다. DB 내용은 언제든 파일에서 다시 만들 수 있다. 다만 변경 이력(`knowledge_history`)은 DB 에만 남는다.

### 12-1. 마이그레이션

```bash
python scripts/db_run.py migration -- python -m alembic upgrade head   # 저장소 루트. 접속은 .env.migration 의 RECON_DB_MIGRATION_URL (recon.db.load_migration_settings), 실행 역할 이름은 RECON_DB_APP_ROLE
python scripts/db_run.py migration -- python -m alembic current        # 버전 표 recon.alembic_version
```

- 리비전 `0001_kms_schema` 은 `recon` 스키마에 다음 표를 만든다: `index_version` · `knowledge_doc` · `knowledge_pending` · `knowledge_doc_item` · `index_version_doc` · `access_current` · `doc_relation` · `knowledge_history` · `access_sync_state`
- 리비전 `0002_runtime_grants` 는 표를 바꾸지 않고 실행 역할 권한만 13-1 매트릭스로 맞춘다 (#68). 마이그레이션은 마이그레이션 역할로만 실행하고, 실행 역할 접속 정보로는 실패한다
- 이 PR 이 머지되기 전에 0001 을 고쳐 왔으므로, 그 사이 이전 0001 로 만든 로컬 DB 는 `alembic downgrade base` 뒤 다시 `upgrade head` 한다(이력이 지워지므로 개발 DB 에서만)
- 리비전 `0003_workflow_runs` 는 LangGraph 체크포인트 표 4개(`checkpoint_migrations` · `checkpoints` · `checkpoint_blobs` · `checkpoint_writes`, `langgraph-checkpoint-postgres` 3.2.1 의 `MIGRATIONS` 10개와 같은 정의, 인덱스는 빈 표라 비동시 생성)와 실행 등록 `workflow_run` · 실행 지식판 `workflow_run_knowledge` · 단계 digest `workflow_step_digest` · 감사 원장 `workflow_audit` · 검토 회차 `review_round` · 검토 결정 `review_decision` 을 만들고 실행 역할 권한을 13-1 매트릭스로 준다 (E13-02 #19, 14절). `checkpoint_migrations` 에 v0 ~ 9 를 넣어 라이브러리 버전 표와 맞춘다 — 라이브러리 `setup()` 을 쓰지 않는다
- `downgrade 0002_runtime_grants` 는 0003 의 표 · 함수를 지운다. 감사 · 결정 이력도 사라지므로 개발 · 테스트 DB 에서만 쓴다
- `downgrade base` 는 이 리비전이 만든 표 · 함수만 지운다. 이력도 함께 사라지므로 개발 · 테스트 DB 에서만 쓴다. `downgrade 0001_kms_schema` 는 실행 역할 권한만 회수한다(13-3 롤백)

### 12-2. import

```bash
python scripts/kms_import.py                               # data/knowledge · rules/derived_docs.yaml · rules/kms_approved_editions.yaml 고정, 신뢰 경계는 저장소 루트
python scripts/kms_import.py --allow-replay-assumptions    # 리플레이 가정 판(observed_kind=replay_assumption)까지 허용
python scripts/kms_consistency.py                          # 표별 행 수 · digest, 활성 색인 판, 권한 동기화 상태, 시퀀스 (원문 없음)
```

- 출력은 `imported` · `unchanged` 한 줄이다. 실패하면 표준 오류에 고정 코드 하나만 쓴다(본문 · 경로 · 비밀 · traceback 없음)
- 종료 코드: 0 성공, 2 입력 · 설정 · import 실패(`kms_*` 코드 · `DbConfigError`), 3 인증, 4 연결, 5 확장 (`db_env.py` 와 같다)
- 판 하나의 오류(형식 · 승인 불일치 등)도 import 전체를 실패시키고 `access_sync_state=failed` 로 검색을 막는다(fail-closed). 고친 뒤 다시 실행한다
- 한 번에 하나만 돈다(세션 advisory lock). 기다린 쪽은 잠금을 얻은 **뒤에** 파일을 읽고, 커밋 직전에 파일 해시를 다시 확인해 바뀌었으면 `kms_input_changed` 로 롤백한다. 같은 입력을 다시 넣으면 아무것도 바꾸지 않는다

| 코드 | 뜻 | 조치 |
|---|---|---|
| `kms_invalid_knowledge` | 파일 형식 · 같은 판 중복 · 저장소 루트부터 입력까지 경로 중 심링크 · junction · 저장소 밖 | 파일을 고친다 (`scripts/build_knowledge.py` 검사) |
| `kms_edition_conflict` | 이미 들어간 판(`id` · `version`)의 내용이 다르다 | 판을 올린다. 기존 판 내용은 바꿀 수 없다 |
| `kms_observation_immutable` | 이미 들어간 판의 관측 시각 · 근거가 다르다 | 관측 칸은 바꿀 수 없다. 원인을 확인한다 |
| `kms_unapproved_source` | 승인 출처(파일 KMS · 저장소 규칙 파일) 밖 | 승인 출처로만 넣는다 |
| `kms_schema_not_ready` | 마이그레이션 안 됨 · 리비전 다름 | 12-1 |
| `kms_input_changed` | 실행 중 입력 파일이 바뀜 | 다시 실행 |
| `kms_approval_list_invalid` | 승인 목록(`rules/kms_approved_editions.yaml`)이 없거나 형식 · 해시 · 중복 오류. `access_sync_state=failed` | 목록을 고친다 (PR 리뷰) |
| `kms_approval_mismatch` | 목록에 있는 판의 `content_hash` · `edition_hash` 가 파일과 다르거나 파일 권한이 목록 상한보다 넓음. 그 판 권한 제외 · `access_sync_state=failed` | 판을 올리거나 목록을 고친다 (PR 리뷰) |
| `kms_lock_timeout` | 다른 import 가 잠금을 오래 잡고 있음 (대기 상한 초과) | 다른 실행이 끝났는지 확인하고 다시 실행 |
| `kms_access_unverifiable` | KMS 폴더를 읽을 수 없어 권한을 확인하지 못함. 커밋 직전 재검증에서 입력 경로가 신뢰 경계(링크 · junction · 기대 위치)를 벗어난 경우도 이 코드(최초 읽기에서는 `kms_invalid_knowledge`). `access_sync_state=failed` | 폴더 · 권한 확인 뒤 다시 실행 |
| `kms_role_not_separated` | 실행 역할이 `recon` 스키마 · 객체를 소유하거나 `recon` CREATE 권한이 있다(단일 역할 구성). 잠금 · `syncing` 기록 **전에** 멈추므로 DB 에 아무것도 쓰지 않고, 이전 `verified` 가 남는다 — 아래 「실패한 import 뒤 운영 보호」 대상. `kms_consistency.py` 도 같은 코드로 멈춘다 | 13-2 이전 절차 |
| `kms_import_failed` | 그 밖의 실패 | 다시 실행. 반복되면 사람이 확인 |

**두 단계 실행 (권한 제한 먼저, 검증이 끝나야 검색 허용)**

0. 잠금을 잡은 직후, 입력을 읽기 전에 `access_sync_state` 를 `syncing` 으로 커밋한다. 이때부터 검증이 끝날 때까지 검색 · 재구성은 권한이 없는 것으로 본다
1. Phase A — 권한 제한만 따로 커밋한다(목록에서 빠진 판의 `withdrawn` 전환 포함): 사라졌거나 읽을 수 없는 판(읽지 못한 파일은 DB 에 기록된 위치 `kms_path` 로 판을 찾는다)과 승인 상태가 `approved` 가 아닌 판은 `access_current` 에서 빼고, `llm_allowed` → `code_only` 로 낮아진 판은 낮춘다. 상태는 `syncing` 그대로 둔다
2. Phase B — 커밋 직전 입력 재검증, 색인 · 권한 확대 · 관계 · 활성 판 교체, `access_sync_state='verified'` 를 한 트랜잭션으로 커밋한다. 바뀐 것이 없는 실행도 재검증에 성공해야만 `verified` 로 돌아간다

Phase B 가 실패해 롤백돼도 Phase A 에서 막은 권한은 되살아나지 않는다. 실패하면(입력 변경 포함) `access_sync_state` 를 `failed` 로 바꾼다. 프로세스가 죽거나 연결이 끊겨 `failed` 를 쓰지 못해도 `syncing` 이 남으므로 검색은 막힌 채다. `verified` 는 정상 import 가 끝나야만 돌아온다. 재구성 함수도 `verified` 가 아니면 권한을 돌려주지 않는다. import 가 바꾸는 승인 상태는 `approved` ↔ `withdrawn` 뿐이고(승인 목록 · 규칙 파일 기준), `approved` 가 아닌 판에는 권한을 주지 않는다(`pending` · `rejected` · `revoked` 와 사람 승인 · 재승인은 #27). 파일 위치만 바뀐 판(`kms_path`)은 같은 판으로 보고 위치와 이력만 갱신한다.

**실패한 import 뒤 운영 보호 (PR #69 리뷰 R12)**

`syncing` 이 검색을 막는 것은 상태 기록이 성공했을 때뿐이다. 다음 경우에는 이전 `verified` 와 `access_current`(`llm_allowed` 포함)가 그대로 남는다.

- 잠금을 얻은 뒤 `syncing` 기록 자체가 실패한 경우(DB 연결 끊김 등)
- `syncing` 을 쓰기 전에 끝난 경우(설정 · 인증 · 연결 · 스키마 오류, 강제 종료)

이때 DB 의 권한 행은 바뀌지 않았어도, 파일 KMS 에서는 이미 권한이 철회 · 하향됐을 수 있다. 그래서 **실패한 import 뒤에는 `verified` 상태만으로 권한이 유효하다고 볼 수 없다.** 운영 계약은 다음과 같다(이번 PR 에는 소비자가 없어 문서 계약으로 둔다).

1. **감지.** import 를 돌린 쪽(운영자 · 작업 실행기)은 종료 코드와 출력으로 결과를 판정한다.
   - 정상 완료는 종료 코드 0 과 `imported` · `unchanged` 한 줄이 함께 있을 때뿐이다
   - 종료 코드가 0 이 아니거나 출력 없이 끝나면(신호로 종료 · 강제 종료) 실패로 본다. 실패 코드는 12-2 표와 `db_env.py` 종료 코드 중 무엇이든 해당한다
   - 상태 기록 실패는 `kms_consistency.py` 로도 확인할 수 있다. 실패한 실행을 시작한 시각보다 `access_sync_state.checked_at` 이 이르면, 남아 있는 `verified` 는 그 실행 전의 값이다
2. **멈춤.** 실패를 감지하면 정상 import 가 끝날 때까지 그 DB 를 쓰는 다음 작업을 멈춘다. 상태 값이 `verified` 로 보여도 멈춘다.
   - 검색(#24)과 Context Builder 입력
   - 지식 본문 읽기(청크 생성 포함)
   - 외부 임베딩 호출(#21)
3. **복구.** 원인을 고치고 import 를 다시 돌려 1 의 정상 완료를 확인한 뒤에만 멈춤을 푼다. 실패 원인을 고칠 수 없으면 마이그레이션 역할이 `access_sync_state` 를 `failed` 로 바꿔 DB 쪽에서도 막는다(절차 · 권한 범위는 13-4)

### 12-3. #24 검색 · #27 승인이 지킬 계약

- **#24 검색**은 다음 순서를 지킨다. ① `access_sync_state.status = 'verified'` 가 아니면 검색하지 않는다(fail-closed) ② `access_current` 와 inner join 한다. 행이 없는 판은 결과에 넣지 않는다 ③ 관측 정책 검증과 정밀도별 관측 가능 여부 판정(아래 「#24 관측 판정 계약」, #17 · #56 · #57 과 같은 규칙). 단순 시각 비교 `observed_at <= as_of` 를 SQL 선행 필터로 써서 정책을 대신하거나, 정책 판정 전에 후보를 지우지 않는다(`day` 정밀도의 같은 날 판이 빠지거나 `month` 정밀도의 `ObservationAmbiguous` 가 묻힌다) ④ 판정용 질의에서만 `effective_from/to` 를 적용한다. 색인 판 구성(`index_version_doc`)에는 승인되지 않은 판도 들어 있으므로, 구성원이라는 사실만으로 검색 대상으로 보지 않는다. `llm_allowed` 가 아닌 판은 LLM 입력에 넣지 않는다
- **관측 판정은 SQL 시각 비교 하나로 끝나지 않는다.** DB 는 관측 4칸(`observed_at` · `observed_basis` · `observed_precision` · `observed_kind`)을 보존할 뿐이고, 판정 규칙은 런타임 `recon.knowledge.is_observable` · `KnowledgeBase.observable` 과 같아야 한다. #24 는 같은 규칙을 그대로 재사용하거나 같은 결과를 내는지 테스트로 묶는다:
  - `observed_kind='replay_assumption'` 판은 호출자가 명시적으로 허용할 때만 쓴다(`allow_replay`, 기본 거부 `replay_assumption_not_allowed`). `observed` 판은 `observed_precision='second'` 만 유효하다
  - 정밀도별 판정: `second` 는 `observed_at <= as_of`, `day` 는 KST 날짜 비교(`kst_date(observed_at) <= kst_date(as_of)`), `month` 는 KST 기준 기준 시점의 달이 관측 달과 같으면 **판정 불가 `ObservationAmbiguous`(fail-closed)**, 기준 시점이 관측 달보다 앞이면 안 보임, 뒤면 보임(`recon.knowledge` 의 판정 함수와 같음). 날짜만 있는 기준 시점은 KST 그날 0시로 본다. 날짜 경계는 `recon.clock.kst_date` · `daily_cutoff` 를 쓴다
  - 미관측 후속 판에 의한 `effective_to` 노출 방지: 아직 관측되지 않은 다음 판의 시작일로 끝난 `effective_to` 는 숨기고, 관측된 다음 판의 시작일(없으면 열림)로 되돌린다(`KnowledgeBase.observable` 과 같은 결과)
  - 권한은 과거 시점이어도 현재 값(`access_current`)을 쓰고, `access_sync_state` 가 `verified` 가 아니면 쓰지 않는다. `verified` 여도 실패한 import 뒤 운영 멈춤 중이면 쓰지 않는다(12-2 「실패한 import 뒤 운영 보호」)
- #24 는 ① 을 빼먹으면 권한 확인에 실패한 상태에서도 `access_current` 를 쓰게 된다. 이 확인이 없으면 검색이 거부되는지를 #24 의 테스트로 둔다 (이번 PR 에는 `access_sync_state` 를 읽는 소비자가 없다)
- 과거 시점을 재구성해도 권한은 **항상 현재 값**을 쓴다(`recon.kms_db.reconstruct_at`). `as_of` 는 시간대가 있는 시각만 받고, `recorded_at <= as_of` 인 이력을 `(recorded_at, history_id)` 순으로 적용한다. 첫 기록 전 시점은 「기록 없음」이다. DB 기록 시각 이전 상태를 추정하지 않는다. `recorded_at` 은 그 import 트랜잭션의 **시작 시각**이라, import 가 도는 동안의 시각으로 재구성하면 커밋 뒤에 결과가 달라질 수 있다. 결과가 고정되는 것은 현재 활성 판의 `activated_at` 이전 시각뿐이다
- **승인 근거 (2026-12-11 결정, PR #69 리뷰 R3 · R4)**
  - 파일 KMS 판의 승인 근거는 저장소 승인 목록 `rules/kms_approved_editions.yaml` 의 `(doc_id, version, content_hash, access_scope, edition_hash)` 다 (ADR-010 「보완」). 목록 변경은 PR 리뷰로 승인하고, KMS 생성 스크립트는 목록을 고치지 않는다. 본문 · 개인정보 · 로컬 경로는 넣지 않는다
  - `edition_hash` = `doc_id` · `version` · `content_hash` · `effective_from` · `effective_to` · `observed_at` · `observed_basis` · `observed_precision` · `observed_kind` 의 정규 JSON(`sort_keys`, 구분자 `,` `:`, `ensure_ascii=False`, UTF-8) sha256. 날짜는 `YYYY-MM-DD`, 없는 `effective_to` 는 null, `observed_at` 은 UTC 로 바꾼 ISO 8601. 계산은 `recon.kms_db.edition_hash`
  - 목록의 `access_scope` 는 상한이다. 순위 `code_only`(0) < `llm_allowed`(1) 로 비교해 파일이 넓으면 `kms_approval_mismatch`, 같거나 좁으면 파일 값을 쓴다. 하향은 Phase A 에서 먼저 적용한다
  - 새 판을 더해 이전 판의 `effective_to` 가 바뀌면 이전 판의 `edition_hash` 를 같은 PR 에서 갱신한다. 이미 적재된 판의 관측 4칸은 목록을 바꿔도 바꿀 수 없다(`kms_observation_immutable`)
  - 목록에 있고 두 해시가 같고 권한이 상한 안인 판만 `knowledge_doc` 에 `approved`(근거 `repo_approval_list` · 목록 경로 · 목록 파일 해시)로 들어간다. 목록 파일 해시는 `manifest_digest` 에도 들어간다
  - 목록에 없는 파일 판은 `knowledge_doc` 에 넣지 않고 `knowledge_pending` 에 최소 메타데이터(식별자 · 해시 · 위치)만 둔다. 본문 · 제목은 저장하지 않으며 검색 · 임베딩 · LLM 입력 · 판정 근거로 쓰지 않는다. 승인됐다가 목록에서 빠진 판도 다시 승인될 때까지 여기에 함께 보인다
  - 판 상태: 목록에서 빠진 `approved` 판은 `withdrawn`(권한 제외), 목록에 다시 들어오면 `withdrawn` 인 판만 `approved`. `pending` · `rejected` · `revoked` 는 사람(#27) 전용이라 import 가 바꾸지 않는다
  - 관계 상태: 규칙 파일(`rules/derived_docs.yaml`)에서 빠진 `approved` 관계는 `withdrawn`, 다시 들어오면 `withdrawn` 인 관계만 `approved`. 새 관계는 규칙 파일 PR 리뷰를 근거로 `approved`. `pending` · `rejected` · `revoked` 관계는 상태 · 출처 모두 import 가 바꾸지 않는다. 모든 전환은 이력에 남고, 같은 입력의 반복 import 는 이력을 만들지 않는다
- **#27 승인**: `approval_status` 의 `pending` · `rejected` · `revoked` 값과 사람 승인 기록은 #27 이 쓴다. 지금 import 는 승인 목록에 있는 판(`repo_approval_list`)과 저장소 규칙 파일 관계(`repo_rules_file`)만 `approved` 로 넣고, `withdrawn` 만 시스템이 쓴다. 형식 검증 통과는 승인 근거가 아니다. 승인 상태 · `access_scope` · `observed_kind` 는 서로에서 파생하지 않는다

### 12-4. 이력 보호와 복구

- `knowledge_history` 는 추가만 된다. UPDATE · DELETE · TRUNCATE 는 트리거가 거부하고, `recorded_at` 은 넣는 값과 관계없이 DB 시각(`now()`)으로 정해진다. 판의 내용 · 해시 · 관측 칸도 바꾸거나 지울 수 없다
- 앱 경로(코드 · CLI)에는 트리거를 끄거나 우회하는 기능이 없다
- **복구는 관리 역할만 한다.** 5-1 절차를 따른다. 실행 역할은 이력 UPDATE · DELETE · TRUNCATE 권한 자체가 없고(42501), 마이그레이션 역할(소유자)은 트리거가 거부한다(P0001). 트리거를 끄는 `--disable-triggers` 는 superuser 만 된다
  - 전체 DB 복구(`pg_restore --clean`)는 트리거를 데이터 뒤에 다시 만들므로 그대로 된다
  - 데이터 전용 복구는 이력 표 트리거가 `recorded_at` 을 덮어쓰므로 **`--disable-triggers` 를 반드시 붙인다** (`pg_restore --data-only --disable-triggers --single-transaction --exit-on-error`, 일반 SQL 은 `pg_dump --data-only --disable-triggers` 로 만든 것만). 이 옵션은 superuser 가 필요하다
- 복구 뒤 `python scripts/kms_consistency.py` 출력이 백업 직전 출력과 같은지 본다. 시퀀스 값은 트랜잭션 스냅샷을 따르지 않으므로 두 출력 모두 import 가 돌지 않을 때 만든다(표별 행 수 · digest, 활성 판, 권한 동기화 상태, identity 시퀀스)

### 12-5. 남은 위험

- `syncing` 기록 자체가 실패하거나 `syncing` 을 쓰기 전에 끝나면 이전 `verified` 와 권한 행이 남는다. 입력을 읽기 전이라 바뀌지 않은 것은 DB 에 저장된 권한뿐이다. 파일 KMS 에서는 이미 철회됐을 수 있으므로, 이 상태의 `verified` 로는 권한 유효성을 보장하지 못한다. DB 만으로 막을 수 없는 구간이라, CLI 실패 코드를 보고 정상 import 까지 검색 · 본문 읽기 · 외부 임베딩을 멈추는 운영 보호(12-2 「실패한 import 뒤 운영 보호」)로 막는다
- import 가 도는 동안(`syncing`)에는 바뀐 것이 없어도 검색이 잠시 막힌다. 실행 중 중단되면 다음 정상 import 까지 막힌 채다(fail-closed)
- 경로 검사(링크 · junction · 기대 위치)와 실제 읽기 사이에 경로를 바꾸는 경쟁은 세 OS 에서 이식 가능한 방법으로 완전히 막지 못한다. 처음 읽기와 커밋 직전 재검증 모두 읽기 전에 경계를 다시 확인하고, 해시가 달라지면 `kms_input_changed` 로 거부해 좁힌다. KMS 폴더 쓰기 권한은 저장소 관리자로 한정한다
- 역할 분리(#68) 뒤에도 마이그레이션 · 관리 자격 증명을 가진 사람은 트리거를 끄거나 `alembic downgrade` 로 이력을 표째로 지울 수 있다(소유자 · superuser). 이 자격 증명은 앱 실행 환경에 두지 않는다
- 실행 역할은 import 가 `verified` 를 써야 하므로 `access_sync_state.status` UPDATE 권한이 있다. 실행 역할 자격 증명을 가진 사람은 SQL 로 직접 `verified` 를 쓸 수 있다 (13-4, 2026-12-11 결정: 별도 역할 · 멈춤 표는 두지 않음)

## 13. 역할 분리 (E11-06 #68)

트리거 보호(이력 추가 전용 · 판 불변 칸, 12-4)를 DB 권한의 경계로 만든다. 스키마를 소유하는 마이그레이션 역할과, 필요한 표 · 칸에 필요한 권한만 가진 실행 역할을 나눈다. 결정 근거는 #68 (2026-12-11 사람 승인).

### 13-1. 역할 · 권한 매트릭스

| 역할 | 속성 | 소유 | 쓰는 곳 |
|---|---|---|---|
| 관리 `postgres` | 이미지 superuser | DB `recon`, 확장 `vector` | `bootstrap`, 기존 볼륨 이전(13-2), 백업, 전체 · 데이터 전용 복구(5-1 · 12-4) |
| 마이그레이션 `recon_migrator` | LOGIN, 관리 권한 · 멤버십 없음. DB 에 CONNECT 만 | `recon` 스키마와 그 안의 표 · 시퀀스 · 함수 · 트리거 · 버전 표 전부 | `alembic upgrade`, 실패한 import 뒤 운영 멈춤(13-4) |
| 실행 `recon_app` | LOGIN, 관리 권한 · 멤버십 없음. DB 에 CONNECT · TEMPORARY | 없음 | `check` · `kms_import` · `kms_consistency` · 이후 런타임 |

실행 역할 권한(리비전 `0002_runtime_grants` 가 주고 `check` 가 **유효 권한** 기준으로 검사, 코드 원본 `recon.db.RUNTIME_PRIVILEGES`):

| 표 | SELECT | INSERT | UPDATE | DELETE |
|---|---|---|---|---|
| `alembic_version` | ● | | | |
| `index_version` | ● | ● | `status` · `activated_at` · `retired_at` 칸만 | |
| `knowledge_doc` | ● | ● | `effective_from` · `effective_to` · `kms_path` · `approval_status` · `file_hash` · `approval_source_kind` · `approval_source_path` · `approval_source_hash` 칸만 | |
| `knowledge_pending` | ● | ● | `content_hash` · `file_hash` · `kms_path` · `last_seen_index_version_id` 칸만 | ● |
| `knowledge_doc_item` · `index_version_doc` · `knowledge_history` | ● | ● | | |
| `access_current` | ● | ● | `access_scope` · `source_file_hash` · `updated_at` 칸만 | ● |
| `doc_relation` | ● | ● | `approval_status` · `origin_hash` · `approval_source_hash` 칸만 | |
| `access_sync_state` | ● | ● | `status` · `checked_at` · `manifest_digest` 칸만 | |
| `checkpoint_migrations` | | | | |
| `checkpoints` | ● | ● | `checkpoint` · `metadata` 칸만 (라이브러리 UPSERT) | |
| `checkpoint_blobs` | ● | ● | | |
| `checkpoint_writes` | ● | ● | `channel` · `type` · `blob` 칸만 (라이브러리 UPSERT) | |
| `workflow_run` | ● | ● | `lifecycle` · `analysis` · `reason` · `steps` · `proposal_ids` · `prompt_version` · `execution_epoch` · `finished_at` · `updated_at` 칸만 | |
| `workflow_run_knowledge` · `workflow_step_digest` · `workflow_audit` · `review_round` · `review_decision` | ● | ● | | |

- 모든 표: TRUNCATE · REFERENCES · TRIGGER · MAINTAIN 없음. ALTER · DROP · `DISABLE TRIGGER` 는 소유자만 된다
- identity 시퀀스 3개는 SELECT 만(`kms_consistency` 가 `last_value` 를 읽음). identity 칸 INSERT 는 시퀀스 권한을 쓰지 않으며, `nextval` · `setval` 직접 호출은 거부된다 (2026-12-11 PG 18.7 실측)
- 체크포인트 세 표에 실행 역할 DELETE 가 없다. 라이브러리 `setup()` · `delete_thread()` · `prune()` 은 실행 역할로 42501 이다. 정리는 14-4 의 사람 승인 운영 명령만 한다 (#19 Q6)
- `recon` 함수 4개(0003 의 `protect_workflow_run` 포함)는 `PUBLIC` EXECUTE 를 회수한다. 트리거는 EXECUTE 권한 없이도 발화한다(실측)
- `recon` 스키마: 실행 역할 USAGE 만(CREATE 없음). `PUBLIC` 에는 스키마 · 표 · 칸 · 시퀀스 · 함수 권한이 없다. `recon` 대상 · 실행 역할 소유의 기본 권한(`pg_default_acl`)은 두지 않는다. GRANT OPTION 은 누구에게도 주지 않는다
- 두 겹 보호: 실행 역할의 금지 작업은 권한 오류(SQLSTATE 42501), 소유자의 이력 UPDATE · TRUNCATE · 불변 칸 변경은 트리거 오류(P0001 `immutable_record`)로 거부된다
- `check` 가 실패로 보는 것: 기대 리비전 아님, 실행 역할의 관리 속성 · 멤버십 · `SET ROLE` 가능한 다른 역할, `recon` 소유자(마이그레이션 역할)의 NOLOGIN · 관리 속성 · 멤버십(양방향), 어느 DB 에서든 실행 역할의 CREATE 또는 DB 권한 GRANT OPTION(`CONNECT` · `TEMPORARY` 자체는 허용), 실행 역할 소유 객체(공유 객체 포함), 위 매트릭스와 다른 표 · 칸 · 시퀀스 · 함수 유효 권한(빠진 권한 포함), GRANT OPTION, `PUBLIC` 권한, 기본 권한
- 실행 역할 이름은 비밀이 아닌 `RECON_DB_APP_ROLE` 로 0002 에 넘긴다. 0002 는 그 역할이 LOGIN · 관리 권한 없음 · 현재 마이그레이션 역할이 아님 · 마이그레이션/관리 역할과 서로 멤버 아님(간접 포함) · `recon` 객체 소유 아님을 확인하지 못하면 아무것도 바꾸지 않고 실패한다. 역할 이름은 식별자 인용으로만 SQL 에 넣는다

### 13-2. 기존 단일 역할 볼륨 이전 (사람 실행)

#68 이전 볼륨은 실행 역할이 `recon` 스키마 · 객체를 소유한다. 새 코드에서 `bootstrap` 은 `Single-role schema detected` 로, `kms_import` · `kms_consistency` 는 `kms_role_not_separated` 로 멈춘다. 다음 절차로 옮긴다. **스크립트 · CI · 테스트는 개발 볼륨에서 이 절차를 자동 실행하지 않는다.** `REASSIGN OWNED` 는 그 DB 의 대상 역할 소유 객체 전부를 옮기므로 쓰지 않고, 허용 목록의 객체만 객체별로 옮긴다.

아래 SQL 은 `psql` 변수로 역할 이름을 받는다. 관리 역할로 업무 DB 에 접속한다.

```bash
docker compose exec -T db psql -U postgres -d recon -v ON_ERROR_STOP=1 \
  -v owner_role=recon_app -v new_owner=recon_migrator -v app_role=recon_app -v migrator_role=recon_migrator
```

1. import 가 돌지 않는 상태에서 `python scripts/kms_consistency.py` 출력을 저장할 수 없으므로(`kms_role_not_separated`), **이전 커밋의 코드**로 출력을 저장하거나 관리 역할로 전체 백업(`-Fc`, 5-1)을 먼저 만든다. 백업 없이 진행하지 않는다
2. 사전 확인: 아래 질의를 `owner_role=recon_app` 으로 실행한다. **결과가 0행이 아니면 이전하지 않고 멈춘다** (예상 밖 객체 · 이름이 다른 인덱스 · 공유 객체 · 다른 DB 의 객체 · 기본 권한 · `recon` 스키마 USAGE 와 DB 접속 권한 밖의 권한 부여 · 빠진 객체). 원인을 사람이 확인한다. 허용하는 권한 부여는 현재 DB 의 CONNECT · TEMPORARY(`bootstrap` 이 관리)와 `recon` 스키마 USAGE 뿐이고 모두 GRANT OPTION 이 없어야 한다. 다른 DB 권한 · DB CREATE · 스키마 CREATE 는 행으로 나온다. 스키마 소유자 자신의 권한은 소유권으로 따로 보므로 제외한다

<!-- e1106:ownership-precheck -->
```sql
WITH owner AS (SELECT oid FROM pg_roles WHERE rolname = :'owner_role'),
expected_tables(name) AS (VALUES ('alembic_version'), ('index_version'), ('knowledge_doc'),
    ('knowledge_pending'), ('knowledge_doc_item'), ('index_version_doc'), ('access_current'),
    ('doc_relation'), ('knowledge_history'), ('access_sync_state')),
expected_seqs(name) AS (VALUES ('index_version_index_version_id_seq'),
    ('doc_relation_relation_id_seq'), ('knowledge_history_history_id_seq')),
expected_funcs(name) AS (VALUES ('history_recorded_at'), ('reject_immutable'), ('protect_knowledge_doc')),
expected_indexes(tbl, name) AS (VALUES ('alembic_version', 'alembic_version_pkc'),
    ('index_version', 'index_version_pkey'), ('index_version', 'index_version_one_active'),
    ('knowledge_doc', 'knowledge_doc_pkey'), ('knowledge_doc', 'knowledge_doc_effective'),
    ('knowledge_pending', 'knowledge_pending_pkey'), ('knowledge_doc_item', 'knowledge_doc_item_pkey'),
    ('knowledge_doc_item', 'knowledge_doc_item_lookup'), ('index_version_doc', 'index_version_doc_pkey'),
    ('access_current', 'access_current_pkey'), ('doc_relation', 'doc_relation_pkey'),
    ('doc_relation', 'doc_relation_unique'), ('knowledge_history', 'knowledge_history_pkey'),
    ('knowledge_history', 'knowledge_history_lookup'), ('access_sync_state', 'access_sync_state_pkey')),
tbl AS (SELECT c.oid, c.reltoastrelid FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'recon' AND c.relkind = 'r' AND c.relname IN (SELECT name FROM expected_tables)),
owned_rel AS (SELECT c.oid, c.relkind, n.nspname, c.relname FROM pg_class c
              JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relowner = (SELECT oid FROM owner))
SELECT 'unexpected relation' AS problem, nspname || '.' || relname AS object FROM owned_rel o
 WHERE NOT ((o.nspname = 'recon' AND o.relkind = 'r' AND o.oid IN (SELECT oid FROM tbl))
         OR (o.nspname = 'recon' AND o.relkind = 'S' AND o.relname IN (SELECT name FROM expected_seqs))
         OR (o.nspname = 'pg_toast' AND o.relkind = 't' AND o.oid IN (SELECT reltoastrelid FROM tbl))
         OR (o.nspname = 'recon' AND o.relkind = 'i' AND EXISTS (SELECT 1 FROM pg_index i
               JOIN pg_class t ON t.oid = i.indrelid JOIN expected_indexes e ON e.tbl = t.relname AND e.name = o.relname
               WHERE i.indexrelid = o.oid AND i.indrelid IN (SELECT oid FROM tbl)))
         OR (o.nspname = 'pg_toast' AND o.relkind = 'i' AND EXISTS (SELECT 1 FROM pg_index i
               WHERE i.indexrelid = o.oid AND i.indrelid IN (SELECT reltoastrelid FROM tbl))))
UNION ALL
SELECT 'missing relation', 'recon.' || name FROM expected_tables
 WHERE NOT EXISTS (SELECT 1 FROM owned_rel WHERE nspname = 'recon' AND relkind = 'r' AND relname = name)
UNION ALL
SELECT 'missing index', 'recon.' || e.name FROM expected_indexes e
 WHERE NOT EXISTS (SELECT 1 FROM owned_rel WHERE nspname = 'recon' AND relkind = 'i' AND relname = e.name)
UNION ALL
SELECT 'missing sequence', 'recon.' || name FROM expected_seqs
 WHERE NOT EXISTS (SELECT 1 FROM owned_rel WHERE nspname = 'recon' AND relkind = 'S' AND relname = name)
UNION ALL
SELECT 'unexpected function', p.oid::regprocedure::text FROM pg_proc p
  JOIN pg_namespace n ON n.oid = p.pronamespace
 WHERE p.proowner = (SELECT oid FROM owner)
   AND NOT (n.nspname = 'recon' AND p.pronargs = 0 AND p.proname IN (SELECT name FROM expected_funcs))
UNION ALL
SELECT 'missing function', 'recon.' || name || '()' FROM expected_funcs
 WHERE NOT EXISTS (SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
                    WHERE n.nspname = 'recon' AND p.proname = name AND p.pronargs = 0
                      AND p.proowner = (SELECT oid FROM owner))
UNION ALL
SELECT 'unexpected type', t.oid::regtype::text FROM pg_type t
 WHERE t.typowner = (SELECT oid FROM owner)
   AND t.typrelid NOT IN (SELECT oid FROM owned_rel)
   AND t.typelem NOT IN (SELECT reltype FROM pg_class WHERE oid IN (SELECT oid FROM owned_rel))
UNION ALL
SELECT 'unexpected schema', nspname FROM pg_namespace
 WHERE nspowner = (SELECT oid FROM owner) AND nspname <> 'recon'
UNION ALL
SELECT 'schema owner differs', 'recon' WHERE NOT EXISTS
  (SELECT 1 FROM pg_namespace WHERE nspname = 'recon' AND nspowner = (SELECT oid FROM owner))
UNION ALL
SELECT 'default privileges', defaclobjtype::text FROM pg_default_acl WHERE defaclrole = (SELECT oid FROM owner)
UNION ALL
SELECT 'shared or other database object', coalesce(d.datname, '(shared)') || ':' || s.classid::regclass::text
  FROM pg_shdepend s LEFT JOIN pg_database d ON d.oid = s.dbid
 WHERE s.refclassid = 'pg_authid'::regclass AND s.refobjid = (SELECT oid FROM owner) AND s.deptype = 'o'
   AND (s.dbid = 0 OR s.dbid <> (SELECT oid FROM pg_database WHERE datname = current_database())
        OR s.classid NOT IN ('pg_class'::regclass, 'pg_proc'::regclass, 'pg_type'::regclass,
                             'pg_namespace'::regclass))
UNION ALL
SELECT 'unexpected privilege', coalesce(d.datname, '(shared)') || ':' || s.classid::regclass::text
       || ':' || s.objid::text
  FROM pg_shdepend s LEFT JOIN pg_database d ON d.oid = s.dbid
 WHERE s.refclassid = 'pg_authid'::regclass AND s.refobjid = (SELECT oid FROM owner) AND s.deptype = 'a'
   AND s.classid NOT IN ('pg_database'::regclass, 'pg_namespace'::regclass)
UNION ALL
SELECT 'unexpected database privilege', d.datname || ':' || a.privilege_type
  FROM pg_database d, aclexplode(d.datacl) a
 WHERE a.grantee = (SELECT oid FROM owner)
   AND NOT (d.datname = current_database() AND NOT a.is_grantable
            AND a.privilege_type IN ('CONNECT', 'TEMPORARY'))
UNION ALL
SELECT 'unexpected schema privilege', n.nspname || ':' || a.privilege_type
  FROM pg_namespace n, aclexplode(n.nspacl) a
 WHERE a.grantee = (SELECT oid FROM owner) AND a.grantee <> n.nspowner
   AND NOT (n.nspname = 'recon' AND a.privilege_type = 'USAGE' AND NOT a.is_grantable);
```

3. 마이그레이션 역할을 준비한다. 먼저 `SELECT 1 FROM pg_roles WHERE rolname = 'recon_migrator'` 로 있는지 본다
   - **없으면** 만들고 DB 접속만 준다(아래 `create-migrator`). 비밀번호는 `\password` 로 넣어 평문이 서버 로그에 남지 않게 한다
   - **있으면**(예: 새 볼륨의 `bootstrap` 뒤 전체 백업을 복구한 경우, 5-1) 만들지 않는다. 아래 `existing-migrator-check` 를 `migrator_role=recon_migrator` 로 실행해 **0행일 때만** 재사용한다 — 로그인 가능 · 관리 속성 없음 · 멤버십 없음(양방향) · 이 DB 와 공유 객체에서 소유물 없음 · 현재 DB CONNECT 외 권한 없음 · 기본 권한 없음. 0행이 아니면 멈추고 사람이 원인을 확인한다. 기존 역할을 자동으로 지우거나 다시 만들지 않는다. 자격 증명은 6 의 `alembic upgrade` 가 `.env.migration` 의 주소로 실제 로그인하는 것으로 확인한다

<!-- e1106:existing-migrator-check -->
```sql
WITH m AS (SELECT * FROM pg_roles WHERE rolname = :'migrator_role')
SELECT 'missing role', :'migrator_role' WHERE NOT EXISTS (SELECT 1 FROM m)
UNION ALL
SELECT 'role attribute', rolname FROM m
 WHERE NOT rolcanlogin OR rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls
UNION ALL
SELECT 'membership', r.rolname FROM pg_auth_members a JOIN m ON a.member = m.oid JOIN pg_roles r ON r.oid = a.roleid
UNION ALL
SELECT 'member', r.rolname FROM pg_auth_members a JOIN m ON a.roleid = m.oid JOIN pg_roles r ON r.oid = a.member
UNION ALL
SELECT 'owned object', coalesce(d.datname, '(shared)') || ':' || s.classid::regclass::text
  FROM pg_shdepend s JOIN m ON s.refobjid = m.oid LEFT JOIN pg_database d ON d.oid = s.dbid
 WHERE s.refclassid = 'pg_authid'::regclass AND s.deptype = 'o'
UNION ALL
SELECT 'privilege', coalesce(d.datname, '(shared)') || ':' || s.classid::regclass::text || ':' || s.objid::text
  FROM pg_shdepend s JOIN m ON s.refobjid = m.oid LEFT JOIN pg_database d ON d.oid = s.dbid
 WHERE s.refclassid = 'pg_authid'::regclass AND s.deptype = 'a' AND s.classid <> 'pg_database'::regclass
UNION ALL
SELECT 'database privilege', d.datname || ':' || a.privilege_type
  FROM pg_database d, aclexplode(d.datacl) a, m
 WHERE a.grantee = m.oid
   AND NOT (d.datname = current_database() AND a.privilege_type = 'CONNECT' AND NOT a.is_grantable)
UNION ALL
SELECT 'default privileges', defaclobjtype::text FROM pg_default_acl, m WHERE defaclrole = m.oid;
```

   새로 만들 때:

<!-- e1106:create-migrator -->
```sql
CREATE ROLE :"migrator_role" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
GRANT CONNECT ON DATABASE recon TO :"migrator_role";
```

   이어서 `\password recon_migrator` 로 `.env` 의 `RECON_DB_MIGRATION_PASSWORD` 와 같은 값을 넣는다 (DB 이름이 `recon` 이 아니면 `GRANT` 의 DB 이름을 바꾼다)
4. 소유권 이전: 한 트랜잭션으로 허용 목록 객체만 옮긴다(`new_owner=recon_migrator`). identity 시퀀스 · 인덱스 · TOAST · 행 타입은 표를 따라간다. 이어서 실행 역할에 스키마 USAGE 를 준다

<!-- e1106:ownership-transfer -->
```sql
BEGIN;
ALTER SCHEMA recon OWNER TO :"new_owner";
ALTER TABLE recon.alembic_version OWNER TO :"new_owner";
ALTER TABLE recon.index_version OWNER TO :"new_owner";
ALTER TABLE recon.knowledge_doc OWNER TO :"new_owner";
ALTER TABLE recon.knowledge_pending OWNER TO :"new_owner";
ALTER TABLE recon.knowledge_doc_item OWNER TO :"new_owner";
ALTER TABLE recon.index_version_doc OWNER TO :"new_owner";
ALTER TABLE recon.access_current OWNER TO :"new_owner";
ALTER TABLE recon.doc_relation OWNER TO :"new_owner";
ALTER TABLE recon.knowledge_history OWNER TO :"new_owner";
ALTER TABLE recon.access_sync_state OWNER TO :"new_owner";
ALTER FUNCTION recon.history_recorded_at() OWNER TO :"new_owner";
ALTER FUNCTION recon.reject_immutable() OWNER TO :"new_owner";
ALTER FUNCTION recon.protect_knowledge_doc() OWNER TO :"new_owner";
COMMIT;
```

<!-- e1106:grant-schema-usage -->
```sql
GRANT USAGE ON SCHEMA recon TO :"app_role";
```

5. 사후 확인: 2 의 질의를 `owner_role=recon_migrator` 로 실행해 0행인지, `owner_role=recon_app` 으로 실행해 「빠진 객체」 · 「스키마 소유자 다름」 외의 행이 없는지 본다
6. `.env` 에 `RECON_DB_MIGRATION_PASSWORD` · `RECON_DB_MIGRATION_URL` · `RECON_DB_APP_ROLE` 을, `.env.migration` · `.env.runtime` 에 3-1 의 키를 넣고(세 비밀번호는 서로 달라야 한다) `python scripts/db_run.py migration -- python -m alembic upgrade head`. 0002 가 실행 역할 · `PUBLIC` 의 남은 권한(소유자였던 시기의 칸 단위 권한 포함)을 회수하고 매트릭스만 준다. 권한 정리가 자동이라고 가정하지 않는다 — 7 이 확인한다
7. 3-1 실행기로 `bootstrap`(admin) → `check`(runtime) → `kms_consistency.py`(runtime) 출력이 1 의 출력과 같은지(행 수 · digest · 활성 판 · 동기화 상태 · 시퀀스) → `kms_import.py`(runtime) 가 `unchanged`

### 13-3. 롤백

- 4 가 실패하면 트랜잭션 전체가 되돌아간다. 3 만 끝났으면 관리 역할이 `REVOKE CONNECT ON DATABASE recon FROM recon_migrator` → `DROP ROLE recon_migrator` (소유 객체 없음을 2 의 질의로 먼저 확인)
- 6 뒤 되돌리기: ① 마이그레이션 역할로 `alembic downgrade 0001_kms_schema`(실행 역할 권한만 회수) ② 2 의 질의를 `owner_role=recon_migrator` 로 실행해 0행인지 확인한다. 이전 뒤 새로 생긴 객체가 있으면 되돌리지 않고 멈춘 뒤 아래 백업 복구로 간다 ③ 4 의 이전 SQL 을 `new_owner=recon_app` 으로 실행(같은 허용 목록 객체만 되돌림, `REASSIGN OWNED` 쓰지 않음) ④ `REVOKE CONNECT ON DATABASE recon FROM recon_migrator` → `DROP ROLE recon_migrator` ⑤ 이전 커밋의 코드로 되돌린다
- 위가 실패하거나 데이터가 의심되면: 새 볼륨에 1 의 전체 백업을 이전 커밋의 코드 · 5-1 절차로 복구한다

### 13-4. 실패한 import 뒤 DB 쪽 멈춤

12-2 「실패한 import 뒤 운영 보호」 3 의 DB 쪽 멈춤이다. 원인을 고칠 수 없거나 바로 고치지 못할 때 쓴다.

- **누가**: 마이그레이션 역할(표 소유자). 실행 역할 자격 증명으로 하지 않는다. 관리 역할도 되지만 superuser 를 쓰지 않는다
- **동시성**: import 와 같은 세션 advisory lock(`recon.kms_db._LOCK_ID` = `4985820345547836755`)을 먼저 잡는다. 도는 중인 import 가 끝날 때까지 기다린 뒤 `failed` 를 쓰므로, 진행 중 import 의 `syncing` → `verified` 가 관리자의 `failed` 를 덮어쓰지 않는다

<!-- e1106:operational-hold -->
```sql
SET lock_timeout = '60s';
SELECT pg_advisory_lock(4985820345547836755);
BEGIN;
INSERT INTO recon.access_sync_state (id, status, checked_at, manifest_digest)
VALUES (1, 'failed', now(), NULL)
ON CONFLICT (id) DO UPDATE SET status = 'failed', checked_at = now(), manifest_digest = NULL;
COMMIT;
SELECT pg_advisory_unlock(4985820345547836755);
```

  `pg_advisory_unlock` 결과가 `t` 인지 본다. `lock_timeout` 으로 실패하면 import 가 오래 돌고 있는 것이므로 그 실행을 확인한 뒤 다시 한다

- **해제**: 별도 해제 명령은 없다. 원인을 고친 뒤 사람이 import 를 돌려 정상 완료(종료 코드 0 + `imported` · `unchanged`)를 확인하는 것으로만 푼다. 정상 import 가 `syncing` → `verified` 를 쓴다
- 멈춤 중에는 예약 · 반복 import 를 멈춘다. 원인을 고치기 전에 성공한 import 가 멈춤을 풀지 않게 하기 위해서다
- **실행 역할이 상태 표에 쓸 수 있는 범위**: `access_sync_state` 의 INSERT 와 `status` · `checked_at` · `manifest_digest` 칸 UPDATE (import 의 `syncing` · `verified` · `failed` 기록에 필요). DELETE · TRUNCATE · `id` 변경은 없다
- **잔여 위험 (2026-12-11 결정, 받아들임)**: 위 권한 때문에 실행 역할 자격 증명을 가진 사람은 SQL 로 직접 `verified` 를 쓸 수 있다. 별도 역할이나 멈춤 전용 표는 두지 않는다. 실행 역할 자격 증명은 런타임 환경에만 두고, 상태 변화는 `checked_at` 과 import 실행 기록을 대조해 확인한다
- **감지**는 12-2 그대로다: 종료 코드 0 과 `imported` · `unchanged` 가 함께 있을 때만 정상, 종료 코드가 0 이 아니거나 출력 없이 끝나면 실패. 실패한 실행의 시작 시각보다 `kms_consistency.py` 의 `access_sync_state.checked_at` 이 이르면 남아 있는 `verified` 는 그 실행 전의 값이다. `kms_role_not_separated` 도 쓰기 전에 멈추는 실패이므로 같은 규칙으로 본다

### 13-5. 후속 이슈 인계

- **자격 증명 격리 (모든 후속 런타임)**: 새 런타임 진입점은 시작할 때 `recon.db.assert_runtime_environment()` 를 부르고 3-1 실행기의 `runtime` 역할로 돈다. 런타임 환경에 관리 · 마이그레이션 자격 증명을 두지 않는다
- **배포 때 파일 격리 (#68 리뷰 4차)**: 3-1 실행기는 환경 변수 격리만 준다. 서비스 · 컨테이너로 배포할 때는 런타임 컨테이너 · 프로세스에 관리 · 마이그레이션 자격 증명 파일(`.env` · `.env.migration` 또는 그에 해당하는 비밀)을 **마운트 · 복사하지 않는다**. 마이그레이션은 런타임과 분리된 작업(별도 컨테이너 · 일회성 작업)에서 그 자격 증명만 받아 실행한다
- **공통**: 새 표 · 권한은 각 이슈의 Alembic 리비전으로 마이그레이션 역할이 만든다. 같은 PR 에서 ① 그 리비전에서 실행 역할에 필요한 최소 권한만 부여(`RECON_DB_APP_ROLE`, 식별자 인용) ② `recon.db.RUNTIME_PRIVILEGES` · `RUNTIME_SEQUENCES` ③ `recon.db.EXPECTED_SCHEMA_REVISION`(import · `check` 가 함께 씀) ④ 13-1 매트릭스 ⑤ 이전 허용 목록이 바뀌면 13-2 질의를 고친다. 미래 기능을 예상해 권한을 미리 주지 않는다
- **#19 체크포인터**: 끝났다 — 표 · 권한 · 정리 절차는 14절
- **#21 임베딩 · #24 검색**: 검색은 SELECT 만 필요할 가능성이 높다 — 쓰기 권한을 미리 주지 않는다. 12-3 · 11절 계약(`access_sync_state` 확인 · 운영 멈춤)은 그대로다
- **#27 사람 승인**: `pending` · `rejected` · `revoked` 와 승인 기록 쓰기는 지금 실행 역할의 `approval_status` · `approval_source_*` 칸 UPDATE 로 기술적으로 가능하다. 사람 승인 경로를 별도 역할로 나눌지는 #27 에서 정한다

### 13-6. 단일 역할 볼륨의 데이터 전용 백업(리비전 0001) 복구

13절 이전에 만든 데이터 전용 백업에는 대개 `recon.alembic_version` 행(`0001_kms_schema`)이 들어 있고, `--disable-triggers` 없이 만들었을 수도 있다. 새 볼륨에 그대로 넣으면 버전 행 키가 겹쳐 전체가 롤백되거나(5-1), 이력 트리거가 `recorded_at` 을 덮어쓴다.

1. 기준값: 백업을 만든 볼륨에서 **이전 커밋의 코드**로 `kms_consistency.py` 출력을 저장해 둔다(없으면 그 볼륨의 전체 백업을 먼저 만든다)
2. 새 볼륨: `up` → `bootstrap`(admin) → `python scripts/db_run.py migration -- python -m alembic upgrade 0001_kms_schema` (0002 는 아직 적용하지 않는다)
3. 관리 역할로 **한 트랜잭션** 안에서 아래 준비 SQL 뒤에 데이터를 넣는다. `session_replication_role = replica` 는 이 트랜잭션에서 사용자 트리거(이력 `recorded_at` 덮어쓰기 · 불변 보호)와 외래 키 트리거를 끄므로 `--disable-triggers` 없이 만든 백업에도 같다. superuser 만 할 수 있다. 버전 행은 지운 뒤 백업의 행(`0001_kms_schema`)으로 다시 들어간다

<!-- e1106:legacy-data-restore-prepare -->
```sql
SET session_replication_role = replica;
DELETE FROM recon.alembic_version;
```

   백업 파일을 컨테이너에 복사한 뒤 컨테이너 안 경로로만 다룬다. 호스트 셸의 `<` · `>` · 파이프를 쓰지 않으므로 macOS · Linux · Windows PowerShell 모두 같은 명령이고 인코딩 변환도 없다.

   ```bash
   # 사용자 정의 형식(.data.dump)이면: 넣고 → SQL 로 뽑는다. 종료 코드가 0 이 아니면 여기서 멈춘다 (bash: $?, PowerShell: $LASTEXITCODE)
   docker compose cp backups/recon-legacy.data.dump db:/tmp/legacy.data.dump
   docker compose exec -T db pg_restore --data-only -f /tmp/legacy.data.sql /tmp/legacy.data.dump
   # 일반 SQL(.data.dump.sql)이면 그대로 넣는다
   docker compose cp backups/recon-legacy.data.dump.sql db:/tmp/legacy.data.sql
   # 준비 SQL(-c 두 개)과 데이터(-f)를 한 트랜잭션으로. 순서대로 실행되고 첫 오류에서 버전 행 삭제까지 전부 롤백된다
   docker compose exec -T db psql -U postgres -d recon -v ON_ERROR_STOP=1 --single-transaction -c "SET session_replication_role = replica" -c "DELETE FROM recon.alembic_version" -f /tmp/legacy.data.sql
   # 컨테이너 안 사본을 지운다
   docker compose exec -T db rm -f /tmp/legacy.data.dump /tmp/legacy.data.sql
   ```

   `pg_restore` 와 `psql` 을 파이프로 바로 잇지 않는다 — 앞 단계가 도중에 실패해도 `psql` 은 받은 만큼을 커밋할 수 있다
4. `SELECT version_num FROM recon.alembic_version` 이 `0001_kms_schema` 한 행인지 확인한다. 아니면 멈춘다(백업 리비전이 다름)
5. `python scripts/db_run.py migration -- python -m alembic upgrade head` → `bootstrap`(admin) → `check`(runtime) → `kms_consistency.py`(runtime) 출력이 1 과 같은지 확인한다

## 14. 워크플로 실행 영속화 (E13-02 #19, ADR-011 「E13-02 확정」)

### 14-1. 표의 책임

| 표 | 무엇 | 바뀔 수 있나 |
|---|---|---|
| 체크포인트 4개 | LangGraph 재개용 기술 데이터. 상태 채널(`WorkflowState`)과 내부 채널만 | 실행 역할은 쓰기(UPSERT)만. 삭제는 14-4 |
| `workflow_run` | run ↔ thread 1:1 고정 · 요청자 · 판 · 입력 digest(고정 칸) + 공개 결과 요약(종료 처리 때 기록) | 고정 칸은 권한 · 트리거로 변경 불가. 종료 상태 행은 트리거가 모든 변경 거부 |
| `workflow_run_knowledge` | 실행 등록 때 그 실행이 볼 수 있던 지식판 `(doc_id, version)` 과 당시 접근 범위. 체크포인트와 별개라 정리 뒤에도 남는다 | 추가 전용 |
| `workflow_step_digest` | 노드별 임시 결과 digest(재개 때 문맥 재구성 검증) | 추가 전용 |
| `workflow_audit` | 누가 언제 실행 · 재개 · 정리했는지, 거부 사유 코드, 기록 당시 `execution_epoch`, 폐기(`run_abandoned`)의 근거 거부 감사 id | 추가 전용(UPDATE · DELETE · TRUNCATE 트리거 거부, `recorded_at` 은 DB 시각) |
| `review_round` · `review_decision` | 서버가 연 검토 회차(대상 판 digest 고정, 서버 발급 불투명 참조 `round_ref`)와 결정. 키 `(run_id, proposal_id, decision_version)`. 결정 요청은 `round_ref` 로 회차에 귀속된다 | 추가 전용. 결정 값은 `approve` · `reject` 저장 값만(업무 흐름은 #30) |

체크포인트 이력을 감사 원장으로 쓰지 않는다. 체크포인트를 지워도 등록 · 요약 · 감사 · 결정은 남는다. 모든 칸에는 안전 식별자 · 코드 · 판 · digest · 시각만 들어간다(원문 · 예외 메시지 · 접속 주소 · 비밀 없음).

### 14-2. 연결과 잠금

- 실행 하나는 `recon.db.connect_psycopg` 로 연 **전용 연결 하나**로 세션 advisory lock · 체크포인터 · digest · 종료 기록을 모두 한다. 재연결하지 않는다 — 연결이 끊기면 잠금이 풀리고 그 실행은 더 이상 쓰지 못한다
- `workflow_run.execution_epoch` 로 펜싱한다. 잠금을 얻은 실행이 epoch 를 올리고, digest · 종료 기록은 epoch 일치와 잠금 보유를 조건으로 한다
- 같은 run 을 동시에 재개하면 하나만 잠금을 얻고 나머지는 `run_busy` 다. 연결 풀은 쓰지 않는다

### 14-3. 재개가 확인하는 것

요청자 일치 · 현재 권한(잠금 전과 뒤 두 번) · 종료 여부 · 그래프 / 상태 스키마 판 · `access_sync_state='verified'` · 파일 KMS 실제 입력(승인 목록 판 · 내용 · 권한 상한)과 `access_current` · DB 에 등록된 지식판(`knowledge_doc` 의 승인 상태 · 내용 해시 · 관측 메타데이터 · 적용 기간 · 승인 목록 해시, `access_current.source_file_hash`)과 실제 실행 입력의 일치(시작 · 재개 · 조회 모두, 다르면 `knowledge_unapproved`, 등록 · 체크포인트 전에 거부) · 운영 멈춤 · 체크포인트 strict 복원 · 등록 행 대조 · 입력 digest · 노드별 digest. 하나라도 실패하면 노드를 돌리지 않고 고정 코드로 거부한다. 요청자가 아니거나 없는 run 은 같은 `run_not_found` 이고 감사 행을 남기지 않는다(임의 run 에 기록을 쌓거나 존재를 추론하는 경로 차단). 조회도 같은 현재 권한 · 정책 · 지식판 확인을 거치되(종료 run 포함) DB 에 쓰지 않고 잠금도 잡지 않는다. 그래프 / 상태 스키마 판과 입력 digest 대조는 재개 가능성 검사라 `running` run 에만 한다(종료 run 은 등록 행 요약을 돌려준다).

**실행에 쓴 지식판의 현재 접근 권한.** 재개 가능성 검사와 접근 권한 검사는 따로 한다. 조회 · 재개는 run 의 lifecycle 과 상관없이 `workflow_run_knowledge` 에 기록된 판마다 `knowledge_doc` 승인 상태가 `approved` 이고 `access_current` 행이 있으며 현재 범위가 기록 범위보다 좁지 않은지 확인하고, 같은 판을 현재 파일 승인 목록(`rules/kms_approved_editions.yaml`)과도 대조한다 — 목록에 있고 `content_hash` 가 DB 판과 같으며 승인 범위가 기록 범위보다 좁지 않고 DB 판의 `approval_source_hash` 가 현재 목록 해시와 같아야 한다. 그래서 목록에서 판을 뺐는데 DB 동기화 전이고 현재 관측 지식 집합이 비어 있어도 종료 run 은 거부된다. 승인 목록 읽기 경계는 현재 정책 검사와 같은 함수를 쓴다. KMS 동기화는 승인 목록에서 빠진 판을 `withdrawn` 으로 바꾸고 접근 행을 지우므로, 실행에 쓴 판이 철회되거나 현재 KMS 에서 빠지면 남은 판이 정상이어도 `knowledge_unapproved` 로 거부한다. 이 기록은 체크포인트와 별개라 정리 전 · 후 결과가 같다. 조회의 DB 읽기는 한 `REPEATABLE READ READ ONLY` 트랜잭션 안에서 해서, 동시에 끝난 KMS 동기화의 철회 전 또는 후 한 시점으로만 판정한다. 드라이버 · 연결 장애는 `db_unavailable` 이고 체크포인트 손상(`checkpoint_invalid`)과 구분한다.

**저장 경계 사이 중단 복구.** 체크포인트(또는 노드 pending writes) 저장과 단계 digest 기록은 다른 커밋이다. 그래서 digest 를 **먼저** 기록한다 — 노드가 성공하면 결과를 돌려주기 전에 그 단계 digest 를 fence 아래에서 기록하고, 그 뒤에 LangGraph 가 결과를 저장한다. 따라서 저장된 결과가 있는 단계에는 항상 digest 가 있고, 어느 경계에서 중단돼도 재개는 기록된 digest 로 재생 결과를 대조한다. 결과 없이 digest 만 남은 단계는 다시 실행해 같은 digest 일 때만 이어 가고, 다르면 `resume_context_mismatch`(입력 변경)다. 결과가 있는데 digest 가 없으면 `checkpoint_invalid` 다. 현재 입력으로 digest 를 다시 만들어 믿는 경로는 없다.

**interrupt · resume 값.** 체크포인트의 `__interrupt__` 값은 `{round_ref}`, `__resume__` 값은 `{round_ref, decision(approve · reject)}` 만 허용한다. 저장과 복원에서 같은 검사를 하고, 다르면 저장은 `checkpoint_write_refused`, 복원은 `checkpoint_invalid` 다.

### 14-4. 체크포인트 정리 (사람 승인 운영 명령)

실행 역할에는 체크포인트 DELETE 가 없다. 정리는 사람이 승인한 종료 run 하나씩만, 마이그레이션 역할로 한다. 자동 · 일괄 정리는 없다.

```bash
python scripts/db_run.py migration -- python scripts/workflow_checkpoint_purge.py --run-id <run_id> --approved-by <승인자 참조>
```

- 종료 상태(`completed` · `failed`) run 만 받는다. 그 thread 의 체크포인트 세 표 행 삭제와 감사 `checkpoints_purged`(승인자 포함)를 한 트랜잭션으로 한다
- 정리 뒤에도 공개 결과 요약은 `workflow_run` 에서 그대로 조회된다. 감사 · 결정 · digest 는 남는다

### 14-5. 복구 불가 run 종료 (사람 승인 운영 명령)

재개가 영구 거부(`checkpoint_invalid` · `resume_version_incompatible` · `resume_context_mismatch`)된 run 은 `running` 에 남는다(자동 종료 없음 — 입력을 되돌리면 풀리는 경우가 있다). 새 실행으로 대신하기로 사람이 정하면 마이그레이션 역할로 종료한다.

```bash
python scripts/db_run.py migration -- python scripts/workflow_run_abandon.py --run-id <run_id> --approved-by <승인자 참조> --refusal-id <거부 감사 id> --reason <거부 코드>
```

- 승인은 특정 거부 기록에 귀속된다. `--refusal-id` 는 그 run 의 `resume_refused` 감사 행 id 다
- `running` 이고, 실행 잠금을 얻을 수 있고(실행 중이면 거부), 그 거부 기록의 사유가 `--reason` 과 같은 영구 거부 코드이며, 거부 기록 당시 `execution_epoch` 가 지금과 같을 때만 받는다. 거부 뒤 새 재개가 시작됐으면(epoch 증가) 이전 거부로는 종료하지 않는다 — 새 거부 기록으로 다시 승인한다. 일시 거부(`operations_halted` · 권한 등)는 받지 않는다
- 폐기할 수 있는 거부 사유는 모두 실행 잠금을 쥔 뒤에만 기록되므로 거부 기록의 epoch 는 그 시도의 epoch 다
- `failed` · 그 사유로 바꾸고 epoch 를 올려 남은 실행을 막으며, 감사 `run_abandoned`(승인자 · 근거 거부 감사 id 포함)를 같은 트랜잭션에 남긴다. 감사 · 결정 · digest 는 지우지 않는다
- 그 뒤 14-4 로 체크포인트를 정리할 수 있다

### 14-6. 복구 · 롤백

- 감사 · 결정 · 회차 · digest 표는 `knowledge_history` 와 같은 추가 전용 보호다. 데이터 전용 복구는 12-4 처럼 관리 역할이 `--disable-triggers` 로 한다
- 체크포인트만 잃은 경우: 종료 run 은 요약으로 조회되고, `running` run 은 재개가 `checkpoint_invalid` 또는 처음부터 재실행(체크포인트 · digest 모두 없음)으로 끝난다 — 새 실행으로 대신한다
- 롤백: 새 진입점을 쓰지 않으면 기존 `run_signal` · 파이프라인 경로는 그대로다. 스키마는 `alembic downgrade 0002_runtime_grants`(개발 · 테스트 DB 만)
- 라이브러리를 올릴 때: `MIGRATIONS` 수 · DDL 이 바뀌면 호환 테스트가 실패한다. 새 리비전으로 맞춘 뒤 올린다

# 에이전트 인수인계서: Rust 전환 구현

## 지금까지 확정된 사실

- 스캔 랭킹: `search` 75.1% (메서드, 직접 포팅 불가) > `expand` 21.7% > `canonicalize` 16.9% (expand에 포함) > `prepare` 14.8% > `_money/_annex/_grade` 각 약 5% > `build_chunks` 2.7% > `fit` 2.7% > `parse_articles` 1.5% > `highlight` 0.2%.
- `expand` 구 포트는 verify 749/749, 호출당 4.8배, 전체 1.2배 실측 후 원복·삭제됨.
  재구현 현 포트는 verify **737/737**, 호출당 **1.72배** (구 수치와 혼용 금지).
  `score_bm25_postings` 커널 신규 추출·포팅 완료, verify **512/512**,
  bench 전체 **2.74배**. 2포트 모두 enable 유지 (상세: bottleneck 분석 §9).
- 포팅 패턴: `regex` + `unicode-normalization` 크레이트, `OnceLock` 1회 컴파일, NFKC→정규식→P/S 제거 순서 준수, look-around는 이웃-숫자 검사로 에뮬레이션, 금액 파싱은 i128.

## 핵심 경로·파일

- `app/services/search/normalization.py` — expand/canonicalize/_money/_grade/_annex (포팅 대상)
- `app/services/search/bm25.py` — `score_bm25_postings` 모듈 함수로 추출 완료,
  `search`가 위임 호출 (포팅됨, verify 512/512). RLock + postings 구조 유지.
- `rag/pipeline/chunking.py:77`, `rag/pipeline/rerank.py`, `app/services/document/splitter.py`, `article_parser.py`, `highlighter.py`
- spec 10종: `regulation_search_gui`, `regulation_search_ultra_lite_gui`, `regulation_search_onefile`, `regulation_search_ultra_lite`, `server`, `server_gui`, `internal_regulations`, `internal_regulations_lite`, `regulation_search`, `regulation_search_lite` (+ `.spec` 확장자)
- `scripts/build_rust_ports.py` — 존재함 (cargo 빌드 + lib 배치 + enable,
  순차·공유 CARGO_TARGET_DIR). `scripts/pyi_fast_rust_hook.py` 런타임 훅 포함.
  gui/lite 2종 spec만 frozen 대응 적용됨.

## 환경 함정 (반드시 준수)

1. ARM64 Windows + rustc x86_64 + arm64 `link.exe` 없음 → **네이티브 빌드 불가**. 검증은 x64 Python으로만 된다.
2. x64 venv는 프로젝트 내부 `.venv-x64`를 사용한다 (현 `.fast/state.json`의
   `runtime`이 이 경로를 가리킴. 구 문서의 `$env:TEMP\fast-x64`는 구 방식).
   재현법: `uv venv .venv-x64 --python <x64 cpython 3.13>` 후
   `uv pip install --python .venv-x64\Scripts\python.exe flask numpy httpx`.
   주의: 2026-12-06 문서 작업 시점에 `.venv-x64` 디렉터리는 없음(정리됨) —
   재검증 전에 다시 만들어야 한다.
3. `fast-anything`은 `.fast/state.json`의 `runtime` 인터프리터로 verify/bench를 실행한다 → x64 venv 경로로 교체 필요.
4. 크로스 시도 금지: `CARGO_BUILD_TARGET=aarch64…`는 실패한다. x64 기본 타겟 + `.cargo/config.toml`의 `target-cpu=native` 유지.
5. `disable` 후 `normalization.py` 끝에 개행 1자 diff가 남을 수 있다 → 바이트 동일 복원 확인할 것.
6. bench는 워크로드 전체를 5회 실행한다(이번 실측 기준, 수 분 소요).
   `httpx` 없으면 RAG import에서 실패한다.

## 워크로드 스펙 (현 `fast_workload_scan.py` — 구 15,000건 스펙에서 축소됨)

- 문서 8,000건 fit, 검색·정규화 1,800회(12종×150), 조문파싱 150회,
  하이라이트 2,700회(12종×225), 청킹·RAG 150회. 스캔 wall 약 15.9초.
- 구 스펙(15,000건·3,600회·약 11초)은 구 포트 측정용이며 현 수치와 혼용 금지.
- 쿼리 12종: "휴가 규정 알려줘", "승진 소요기간 기준", "출장비 정산 절차 찾아줘", "비밀문서 보관 절차", "성과 평가 등급 산정 방법", "경조사비 지원 금액", "유연근무제 신청 방법", "징계위원회 구성 내용", "제5조 연차 사용 기준", "별표 1호 수당 지급 기준", "3억원 이하 계약 절차", "5급에서 4급 승진 3년".

## RAM 규칙 (경량 준수)

- Rust 빌드는 `scripts/build_rust_ports.py`가 순차 실행, 공유 `CARGO_TARGET_DIR`
  (`.fast/target`) 사용. RAM이 부족하면 `CARGO_BUILD_JOBS=1`로 실행.
- bench·verify는 한 번에 하나씩, 병렬 실행 금지.

## 정리 상태 (2026-12-06 문서 작업 시점)

- `.venv-x64` 없음(정리됨). `.fast/`는 untracked로 존재(ports 2종·lib `.pyd` 2종·
  `state.json` 포함). `fast_workload_scan.py`·`build_rust_ports.py`·
  `pyi_fast_rust_hook.py`는 untracked로 존재, 정리되지 않음.
- 2포트 모두 enable 유지(`bm25.py`·`normalization.py` 로더 블록 확인).

## 미결정 사항

- `.fast/`를 git에 포함할지, 빌드 시 재생성할지 (권장: 재생성 + 본 문서·스크립트만 커밋)
- 워크로드 스크립트 보관 위치 (권장: `scripts/perf_workload_fast.py`)
- 전체 exe 빌드 실증 여부 (시간 Nal 따라 lite 1종으로 축소 가능)
- [미결] 전체 pytest·pyright 실행 증거 없음 — 재검증 필요
- [미결] 나머지 8종 spec(`internal_regulations*`, `regulation_search*`,
  `server*` 등) frozen 대응 미적용
- [미결] ARM64 네이티브 빌드 미실시 (머신에 arm64 `link.exe` 없음)

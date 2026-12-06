# 병목 조사 + Rust 전환 이득 분석 (fast-anything)

- 측정일: 2026-12-06
- 방법: `fast-anything scan/port/verify/bench` + CodeGraph 탐색
- 상태: 분석용 포트 1건을 verify·bench까지 측정 후 **원복 완료** (제품 코드 변경 없음)

## 1. 결론부터

| 항목 | 결과 |
|---|---|
| 가장 뜨거운 경로 | `BM25Light.search` (전체 실행의 75.1%) — 단, 메서드라 직접 포팅 불가 |
| 포팅 가능 1순위 | `expand_search_text_variants` (21.7%) — **verify 749/749 통과, 호출당 4.8배** |
| End-to-end | 워크로드 기준 **1.2배** (20.25s → 17.07s, 중앙값, 1.1–1.3×) |
| 권장 다음 단계 | ① expand 적용 검토 ② BM25 스코어링 커널 함수 추출 후 포팅 ③ 나머지는 보류 |

핵심 한 줄: 정규화(regex) 서브트리가 BM25 검색 자체보다 먼저 Rust로 옮길 대상이다.
스캔에서 `expand → canonicalize → _money/_grade/_annex` 서브트리는 한 덩어리(21.7%)로
함께 포팅되며, verify는 기록 400 + 홀드아웃 100 + 엣지 49 + 파생 200호출 전부 동일 결과를 냈다.

## 2. 측정 방법 (재현 가능)

대표 워크로드는 `fast_workload_scan.py`(분석 후 삭제됨)로 만들었다. 서버·AI 모델 없이
CPU 경로만 재현한다: 문서 15,000건 fit 후 검색 3,600회, 정규화 3,600회×3종,
청킹·조문파싱 300회, 하이라이트 5,400회, RAG 청크빌드·리랭크 300회. 실행 약 11초.

```powershell
python fast_workload_scan.py
fast-anything scan -- python fast_workload_scan.py
fast-anything port app.services.search.normalization.expand_search_text_variants
# src/lib.rs 작성 후
fast-anything verify app.services.search.normalization.expand_search_text_variants
fast-anything enable app.services.search.normalization.expand_search_text_variants
fast-anything bench
fast-anything disable app.services.search.normalization.expand_search_text_variants
```

CodeGraph는 후보 발굴에 사용했다:

```powershell
codegraph explore "BM25 scoring search hybrid search hot path"
codegraph explore "DocumentSplitter chunking ArticleParser TextHighlighter highlight"
codegraph node BM25Light
```

## 3. 스캔 랭킹 (프로파일 실행 31.85초 기준)

| 순위 | 함수 | 전체 비중 | self | 호출 수 | 판정 |
|---|---|---:|---:|---:|---|
| 1 | `BM25Light.search` (`bm25.py:92`) | 75.1% | 40.0% | 3,600 | ✗ 메서드라 직접 포팅 불가 |
| 2 | `expand_search_text_variants` (`normalization.py:76`) | 21.7% | 0.6% | 10,800 | ✓ 포팅 → **측정 완료** |
| 3 | `canonicalize_search_text` | 16.9% | 1.7% | 198,000 | ↳ expand에 포함되어 함께 포팅됨 |
| 4 | `prepare_bm25_query_terms` | 14.8% | 0.1% | 7,200 | ✓ 가능하나 `tokenize` 콜백이 발목 |
| 5 | `_canonicalize_money` | 7.3% | 1.6% | 198,000 | ↳ expand에 포함 |
| 6 | `_money/_annex/_grade_variants` | 각 약 5% | — | 각 54,000 | ↳ expand에 포함 |
| 7 | `build_chunks_from_text` | 2.7% | 0.3% | 300 | ✓ 가능하나 우선순위 낮음 |
| 8 | `BM25Light.fit` | 2.7% | 1.2% | 1 | ✗ 메서드 + 인덱싱 1회성 |
| 9 | `ArticleParser.parse_articles` | 1.5% | 0.7% | 600 | ✗ 메서드 + 비중 낮음 |
| 10 | `TextHighlighter.highlight` | 0.2% | 0.0% | 5,400 | · 쿼리 패턴 캐시済み, 대상 아님 |

self 비중이 작아 보여도 2~6번은 전부 expand 호출 서브트리 안에 있다.
`expand` 하나를 옮기면 그 아래 정규화 15~20개 regex 패스가 통째로 Rust가 된다.

## 4. 실측: `expand_search_text_variants` 포트

- 구현: `regex` + `unicode-normalization` 크레이트로 충실히 포팅.
  NFKC → 조문/금액/별표 정규식 → 구두점 제거(P/S 카테고리) → 변형 확장 순서를
  Python과 동일하게 유지했고, look-around(`(?<=\d),(?=\d)`)만 이웃-숫자 검사로 에뮬레이션했다.
  모든 패턴은 `OnceLock`으로 1회 컴파일된다.
- verify: **749/749 동일** (기록 400 + 홀드아웃 100 + 엣지 49 + 파생 200).
  엣지(빈 입력, non-ASCII, 초대형 입력) 포함.
- 호출당: Python 344.1µs → Rust 71.6µs, **4.8배**.
- end-to-end(워크로드 전체): 20.25s → 17.07s, **1.2배** (중앙값, 범위 1.1–1.3×, A/A ±8.0%).
- 원복: `fast-anything disable`로 제품 코드 복원 확인 (`git status` 클린).

호출당 4.8배인데 전체가 1.2배인 이유(Amdahl): expand 서브트리가 전체의 약 22%라서,
22% 구간을 1/5로 줄이면 전체는 약 1/(0.78+0.22/4.8) ≈ 1.2배가 된다. 계산과 실측이 일치한다.

## 5. 후보별 전환 이득 분석

### 5.1 `expand_search_text_variants` — 적용 검토 가능 (측정됨)

이득이 실측으로 확정된 유일한 후보다. 쿼리당 1회 호출되는 검색 경로라서,
QPS가 오르면 절약분이 그대로 응답시간에 반영된다. 적용한다면 배포 빌드 파이프라인에
`.fast/lib` 빌드 단계와 `FAST_ANYTHING_DISABLE=1` 폴백을 포함할 것.

### 5.2 `BM25Light.search` — 가장 크지만 형태를 바꿔야 함 (추정 1.5배 내외)

75.1% 중 self 40%가 postings 스코어링 루프다. 메서드는 포팅 대상이 아니라서,
순수 커널을 모듈 함수로 추출하는 리팩터가 선행되어야 한다:

```python
def score_postings(terms, idf_map, postings, doc_len_norm, k1, top_k): ...
```

- 남은 35%는 `prepare → expand` 서브트리라 5.1 적용 시 자동 축소된다.
- 스코어링 루프는 단순 float 연산+dict 누적이라 Rust 커널이 5~10배 정도는 나올 것으로
  추정되나, postings를 매 호출마다 경계 너머로 넘기는 비용이 변수다.
  진짜 이득을 보려면 인덱스 자체를 Rust 측에 두는 설계 변경이 필요할 수 있다.
- 대안: 알고리즘 최적화(조기 종료, 캐시)가 포팅보다 쌀 수 있다. 먼저 캐시 히트율을 볼 것.

### 5.3 `prepare_bm25_query_terms` — expand 이후 재측정 (낮은 우선순위)

14.8% 중 대부분은 내부의 expand 호출이라 5.1 적용 후 사라진다. 잔여분은
`tokenize`(바운드 메서드) 호출 + dedup뿐이라, 굳이 옮긴다면 토크나이저 추출과 함께
묶어야 한다. 단독 포팅은 권장하지 않는다.

### 5.4 `build_chunks_from_text` — 보류 (2.7%)

인덱싱·동기화 시점에 문서당 1회 도는 경로라 쿼리 응답시간과 무관하다.
대량 재인덱싱 시간을 줄이고 싶을 때만 고려. `ArticleParser`/`DocumentSplitter`
인스턴스를 받는 시그니처라 포팅 시 타입 경계 정리도 필요하다.

### 5.5 포팅하지 말 것

- `TextHighlighter.highlight` (0.2%): 쿼리 패턴 캐시가 이미 들어가 있어 잔여분이 거의 없다.
- `BM25Light.fit`, `parse_articles`, `split` 류: 메서드 + 인덱싱 1회성이라 쿼리 경로 이득이 없다.

## 6. 환경 특이사항 (이 머신 한정)

- 이 머신은 Rust 툴체인 x86_64 / Python ARM64라, 빌드된 x64 확장 DLL이 ARM64
  Python에 로드되지 않았다(`DLL load failed`). ARM64용 `link.exe`도 미설치라
  네이티브 ARM64 빌드 자체가 불가했다.
- 그래서 검증·벤치는 x64 Python 3.13 별도 venv(`$env:TEMP\fast-x64`, flask·numpy·httpx만 설치)에서
  수행했고, `.fast/state.json`의 `runtime`만 그 인터프리터로 가리켰다
  (분석용 도구 상태 변경이며 제품 코드와 무관, 분석 후 `.fast/` 통째로 삭제).
- 즉 Python·Rust 모두 x64 에뮬레이션에서 붙은 공정한 대결이며, 네이티브 ARM64 Rust라면
  격차는 더 벌어질 가능성이 크다.

## 7. 권장 순서 (ROI 순)

1. **expand 포트 적용 검토** — 실측 4.8배/전체 1.2배. 배포 파이프라인 정비(빌드·폴백·모니터링)가 전제.
2. **BM25 스코어링 커널 추출** — `search`에서 순수 함수를 분리한 뒤 재측정. 캐시 히트율과 함께 판단.
3. **prepare는 1·2 이후 재측정** — 잔여분이 작으면 손대지 않는다.
4. **build_chunks 등 인덱싱 경로는 보류** — 쿼리 지연과 무관.

## 8. 정리 상태 (분석 시점 — 아래 9절이 최신 상태로 대체)

- 제품 코드: 변경 없음 (`git status` 클린, `tests/test_search_normalization.py` 6 passed).
- 분석 산출물: 워크로드 스크립트·`.fast/`·x64 venv는 전부 삭제, 본 문서만 남김.
- 되돌리기: 적용을 선택한다면 `fast-anything enable <id>` 후 문제 시
  `fast-anything disable <id>` 또는 `FAST_ANYTHING_DISABLE=1` 1회 실행으로 즉시 복구된다.

## 9. Implementation Addendum — 재구현 최종 실측 (2026-12-06, 2포트 enable 유지)

위 1~8절의 수치(expand 호출당 4.8배/전체 1.2배, verify 749/749)는 구 워크로드
(문서 15,000건·검색 3,600회) 기준 구 포트 측정이며, 구현체 삭제 후 재작성된
현 포트의 수치와 직접 비교할 수 없다. 아래가 현재 `.fast/state.json` 기준 최종값이다.

- 워크로드 축소: `fast_workload_scan.py` 현재 스펙은 문서 8,000건 fit,
  검색·정규화 1,800회(`QUERIES` 12종×150), 조문파싱 150회, 하이라이트 2,700회,
  청킹·RAG 150회. 스캔 wall 15.87초.
- 적용 포트 2건, 모두 `enabled: true` 유지:
  - `app.services.search.normalization.expand_search_text_variants` —
    verify **737/737 통과(불일치 0)**, 내역: 기록 500 + 파생 237 + 엣지 37 +
    홀드아웃 100. 호출당 micro 563,981ns → 328,377ns, **1.72배**.
  - `app.services.search.bm25.score_bm25_postings` (신규, `BM25Light.search`에서
    순수 커널 추출 후 `search`가 위임 호출) — verify **512/512 통과(불일치 0)**,
    내역: 기록 500 + 파생 12 + 엣지 4 + 홀드아웃 100.
    호출당 micro 2,382,096ns → 602,617ns, **3.95배**.
- End-to-end bench (`fast_workload_scan.py`, 5회, x86_64 에뮬레이션):
  **5.98초 → 2.20초(중앙값), 2.74배** (범위 2.72–2.74×, CPU 시간 2.78배,
  verdict `faster`, A/A 중앙값 +7.9%). `.fast/lib`에 `.pyd` 2종 배치됨.
- 패키징: `regulation_search_gui.spec`·`regulation_search_lite.spec` 2종만
  frozen 대응 완료(`.fast/lib` BINARY 동봉 + `scripts/pyi_fast_rust_hook.py`
  런타임 훅). 나머지 8종 spec은 미적용.
- 이전 분석(§6)의 ARM64/x64 크로스 제약을 이번에도 그대로 적용:
  빌드·검증 모두 x64에서 수행, ARM64 네이티브 빌드는 미실시.

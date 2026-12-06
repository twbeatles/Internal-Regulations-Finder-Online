# Rust 전환 실제 구현 계획

목표: 분석에서 확정된 Rust 전환 이득을 제품 코드와 배포 exe에 반영한다.
분석: [rust-port-bottleneck-analysis.md](./rust-port-bottleneck-analysis.md) (expand 4.8배/전체 1.2배 실측, 원복 상태)

## 범위

### 포함
1. `expand_search_text_variants` 재포팅 → verify → **enable 유지** (측정값 재확보)
2. `BM25Light.search` 스코어링 커널을 모듈 함수로 추출 → 포팅 → verify → enable
3. `prepare_bm25_query_terms` / `build_chunks_from_text`는 1·2 이후 재측정 후 판단
4. 전 spec 대상 패키징: 빌드 순서 `cargo → enable → PyInstaller`, frozen(`sys._MEIPASS`) 로더 대응
5. 게이트 전부 통과 + 문서 갱신

### 제외
- commit / push (명시 요청 전까지 uncommitted 유지)
- ARM64 네이티브 빌드 (머신에 arm64 `link.exe` 없음 — x64 에뮬레이션 검증으로 대체)
- 전체 exe 빌드 실증 (시간 초과 시 lite 1종 + py_compile로 대체, 미실시는 미해결로 기록)

## 단계

0. Baseline 복원: 워크로드 재생성 + x64 venv + scan + expand port (기록 확보)
1. Expand: Rust 재작성 → verify(불일치 0) → enable → bench 기록
2. BM25: 커널 추출(기존 테스트 통과 필수) → rescan → port → verify → enable → bench
3. 패키징: `scripts/build_rust_ports.py` + spec 10종 + frozen 로더 대응
4. 검증·문서: 전체 pytest, pyright(변경 파일), spec py_compile, 분석문서 addendum

## 게이트 상태 (2026-12-06 실측 기준)

- [x] `fast-anything verify <id>` — mismatch 0: expand 737/737, score 커널 512/512
      (`.fast/state.json`의 `ports.*.verify.failed: 0`으로 확인)
- [x] bench 수치 기록: 5.98초 → 2.20초 중앙값, 2.74배(범위 2.72–2.74×, 5회)
- [x] `git status`가 의도된 변경만 포함: `bm25.py`(커널 추출+enable 블록),
      `normalization.py`(enable 블록), gui/lite 2종 spec, `build_rust_ports.py`,
      `pyi_fast_rust_hook.py`, docs 3종, `.fast/`(untracked) — 범위 외 변경 없음
- [ ] `python -m pytest -q` 전체 통과 — 실행 증거 없음, 미결로 유지
- [ ] `pyright` 변경 파일 0 errors, `*.spec` py_compile 정상 — 실행 증거 없음, 미결로 유지
- [ ] 전 spec 패키징 — gui/lite 2종만 완료, 나머지 8종 미적용 (미결)

## 패키징 설계 제약

- enable 블록은 `../../../.fast/lib` 상대경로로 확장을 찾는다 → frozen에선 `sys._MEIPASS` 기준 탐색 필요
- Lite spec(BM25-only)도 normalization 경로를 쓰므로 동일 혜택 대상 — 제외 금지
- `.fast/`는 untracked: 빌드 스크립트가 cargo 빌드 + lib 배치를 재생성해야 한다
- `FAST_ANYTHING_DISABLE=1` 폴백이 exe에서도 동작해야 한다

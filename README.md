# Who-am-I game 강화학습 프로젝트

인물 맞히기 게임에서 언어 모델이 **질문에 사실대로 답하면서도 정체를 드러내는 단서를 덜 주는 전략**을 학습할 수 있는지 실험했습니다. 질문자(Attacker)는 공개 대화와 인물 검색 결과를 보고 최대 5번의 시도 안에 정답을 추측합니다. 답변자(Defender)는 정답 인물의 사실 카드를 보고 답한다. 두 역할 모두 Qwen3.5-9B를 사용하며, GRPO로 답변자의 LoRA 어댑터만 학습했습니다.

## 학습된 모델 다운로드

36스텝(144판) 학습한 Defender의 최종 LoRA 어댑터(`checkpoint-36`)는 릴리스 페이지의 **Assets**에서 다운로드할 수 있습니다. 어댑터는 원본 모델 `Qwen/Qwen3.5-9B`에 적용할 수 있습니다. [LoRA 어댑터 다운로드 · v1.0.0](https://github.com/PeterLee422/rl-who-am-i/releases/tag/v1.0.0)

## 주요 파일

| 경로 | 내용 |
|---|---|
| [rag-based-test/](rag-based-test/) | 인물 500명의 위키백과 자료, Kiwi BM25 검색 색인과 평가 코드 |
| [data/](stage-1-defender-only/data/) · [environment/](stage-1-defender-only/environment/) | 인물별 사실 카드, 학습·검증·테스트 분할, LangGraph 게임 규칙과 역할별 프롬프트 |
| [grpo/](stage-1-defender-only/grpo/) | Defender 학습 설정, 보상 계산, 학습·평가 스크립트 |
| [baseline_test/](stage-1-defender-only/baseline_test/) · [final-test36/](stage-1-defender-only/baseline-results-mac/metal/final-test36/) | Mac용 대전 실행기와 원본·학습 후 모델의 최종 대전 기록 |
| [실험 보고서](stage-1-defender-only/report-draft.md) · [발표자료](강화학습프로젝트.pptx) | 실험 설계, 학습 결과, 학습 전후 답변 비교 |

## 사용법

**Mac에서 한 판 실행하기.** Apple GPU를 사용하는 Mac에서 Ollama와 Docker Desktop을 실행한 뒤, 저장소 루트에서 아래 명령을 입력합니다. 원본 모델이 양쪽 역할을 맡아 세종대왕(`person-001`) 한 판을 진행합니다.

```sh
ollama pull qwen3.5:9b
docker compose -f stage-1-defender-only/baseline_test/compose.yaml run --rm baseline --target-ids person-001
```

대화와 결과는 `stage-1-defender-only/baseline-results-mac/metal/`에 JSON으로 저장됩니다. 검색 색인 파일이 없으면 먼저 [색인 생성 안내](rag-based-test/README.md)를 따릅니다.

- **학습:** NVIDIA GPU 환경 준비와 GRPO 실행 명령은 [학습 안내](stage-1-defender-only/grpo/README.md)에 있습니다.
- **학습 후 평가:** 최종 LoRA 어댑터를 원본에 병합하고 Mac에서 두 모델을 비교하는 절차는 [최종 테스트 안내](stage-1-defender-only/grpo/final_test.md)에 있습니다.

# Defender GRPO 학습과 평가

Qwen3.5-9B의 Defender LoRA 어댑터를 학습합니다. 질문자와 검색어 생성기는 원본 모델을 사용합니다. 실제 실험은 A100 PCIe 40GB 한 장에서 같은 인물·첫 질문으로 4판씩, 총 36스텝(144판)을 진행했습니다. [학습 설정](configs/pilot.yaml) · [실험 보고서](../report-draft.md)

## 1. 프로젝트를 서버에 준비한다

CUDA 12.8용 PyTorch를 실행할 수 있는 NVIDIA GPU 서버에 저장소를 복사합니다. `rag-based-test/people-bm25.sqlite3`가 필요합니다. 전체 저장소는 VS Code 원격 창으로 복사할 수 있습니다. 학습용 파일만 옮길 때는 로컬 저장소 루트에서 다음을 실행합니다. [Vast.ai 접속](connect.md) · [색인 준비](../../rag-based-test/README.md)

```bash
read -rp 'SSH 대상 (예: root@호스트): ' VAST_TARGET
read -rp 'SSH 포트: ' VAST_PORT
read -rep 'SSH 개인 키 경로: ' VAST_KEY
tar -czf - pyproject.toml uv.lock README.md rag-based-test \
  stage-1-defender-only/{environment,data,tests} stage-1-defender-only/grpo/{configs,src,scripts,__init__.py,requirements.txt} \
  | ssh -i "$VAST_KEY" -p "$VAST_PORT" "$VAST_TARGET" 'mkdir -p /workspace/rl-who-am-i && tar -xzf - -C /workspace/rl-who-am-i'
```

## 2. 원격 A100에서 환경을 준비

서버의 Bash에서 저장소 루트를 기준으로 실행합니다. 설정 스크립트가 의존성을 설치하고 GRPO 테스트를 실행합니다. W&B에 기록하려면 `WANDB_MODE=online`으로 설정하고 로그인합니다.

```bash
cd stage-1-defender-only
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline
grpo/scripts/setup-a100.sh && source ../.venv-grpo/bin/activate
```

## 3. 파일럿을 실행하고 학습을 연장

같은 터미널에서 새 실행 이름을 정합니다. 아래 순서는 학습 전 검증 1판, 학습 12판, 같은 인물로 학습 후 검증 1판입니다.

```bash
RUN_ID=stage1-pilot-01
REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a
OUT="grpo/outputs/$RUN_ID"
EV="grpo/records/$RUN_ID/evaluation"

grpo/scripts/evaluate.sh --run-id "$RUN_ID" --revision "$REV" --split validation --limit 1 --output-dir "$EV/pilot-before"
grpo/scripts/train.sh --run-id "$RUN_ID" --revision "$REV" --group-size 4 --steps 3
grpo/scripts/evaluate.sh --run-id "$RUN_ID" --revision "$REV" --split validation --limit 1 --adapter "$OUT/checkpoint-3" --output-dir "$EV/pilot-after-step3"
python -m grpo.src.compare_evaluations "$EV/pilot-before" "$EV/pilot-after-step3"
```

같은 코드와 설정으로 총 36스텝까지 이어가려면 `grpo/scripts/train.sh --run-id "$RUN_ID" --group-size 4 --steps 36 --resume`을 실행합니다. `--steps`는 파일럿을 포함한 총 그룹 수를 의미합니다. Vast.ai에서 파일럿 후 인스턴스까지 중지하려면 수동 파일럿 대신 새 실행 이름으로 [pilot-and-stop.sh](scripts/pilot-and-stop.sh)를 실행합니다. 이 방식은 Vast.ai CLI에 인스턴스 중지 권한이 필요합니다.

## 턴 보상 실험

게임 종료 보상은 Defender 승리 +1, 패배 −1입니다. 학습 보상은 종료 보상에 `0.1 × (턴 수 − 1)`을 더합니다. 네 판이 모두 완료되고 학습 보상에 차이가 있을 때 어댑터를 갱신합니다. [보상 계산](src/reward.py)

Qwen의 일반 추론 권장값과 달리, 학습은 온도 1에서 전체 토큰 분포로 샘플링합니다(`top_k=0`, `top_p=1.0`). 이렇게 하면 답변을 생성할 때의 토큰 확률과 GRPO 손실에서 비교하는 확률이 같은 기준을 사용합니다. [생성 설정](src/policy.py) · [Qwen 모델 카드](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices)

## 결과 보관과 재접속

- `grpo/outputs/<RUN_ID>/`에 매 스텝의 `checkpoint-N/`, 최종 `adapter/`, 실행 명세 `run.json`이 저장됩니다.
- `grpo/records/<RUN_ID>/`의 `train/`에는 그룹별 공개 답변·추론과 학습 요약이, `evaluation/`에는 검증 대전과 전후 비교에 사용할 기록이 저장됩니다.
- 서버 재접속 후에는 가상환경을 다시 활성화하고 같은 실행 이름으로 재개합니다. 인스턴스를 반납하기 전에 로컬에 해당 실행의 `outputs`와 `records`를 복사한다.

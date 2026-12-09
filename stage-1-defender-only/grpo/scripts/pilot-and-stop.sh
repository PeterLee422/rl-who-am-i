#!/usr/bin/env bash
# 14-game pilot 실행 (끝난 뒤에 Vast.ai instance 종료 요청)

set -euo pipefail

if [[ $# -ne 1 || -z ${1:-} || $1 == */* || $1 == . || $1 == .. ]]; then
  echo "Usage: $0 RUN_ID" >&2
  exit 2
fi
run_id=$1
label=${VAST_CONTAINERLABEL:-}
instance_id=${CONTAINER_ID:-${label#C.}}
if [[ ! $instance_id =~ ^[0-9]+$ || ( -n $label && $label != "C.$instance_id" ) ]]; then
  echo "현재 Vast.ai 인스턴스 ID를 확인할 수 없습니다. CONTAINER_ID와 VAST_CONTAINERLABEL을 확인하세요." >&2
  exit 2
fi
command -v vastai >/dev/null || { echo "Vast.ai CLI가 필요합니다." >&2; exit 2; }

cd "$(dirname "$0")/../.."
out="grpo/outputs/$run_id"
records="grpo/records/$run_id"
before="$records/evaluation/pilot-before"
after="$records/evaluation/pilot-after-step3"
if [[ -e $out ]]; then
  echo "이미 사용 중인 출력 경로입니다: $out. 새 RUN_ID를 사용하세요." >&2
  exit 2
fi
mkdir -p grpo/records
mkdir "$records" || { echo "새 파일럿 기록 경로가 필요합니다: $records" >&2; exit 2; }

echo "파일럿 $run_id 종료 시 Vast.ai 인스턴스 $instance_id 중지를 요청합니다."
echo "진행 로그: $PWD/$records/pilot.log"
exec >> "$records/pilot.log" 2>&1

stop_instance() {
  local status=$?
  trap - EXIT
  echo "파일럿 종료 코드 $status. Vast.ai 인스턴스 $instance_id 중지를 요청합니다."
  if ! vastai stop instance "$instance_id"; then
    echo "자동 중지 요청 실패. Vast.ai 콘솔에서 인스턴스를 중지하세요." >&2
    if (( status == 0 )); then status=1; fi
  fi
  exit "$status"
}
trap stop_instance EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

echo "원본 모델 검증 1판"
grpo/scripts/evaluate.sh --run-id "$run_id" --split validation --limit 1 --output-dir "$before"
revision=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$before/evaluation.json")

echo "Defender 학습 3그룹 × 4판"
grpo/scripts/train.sh --run-id "$run_id" --revision "$revision" --group-size 4 --steps 3

echo "checkpoint-3 검증 1판과 전후 비교"
grpo/scripts/evaluate.sh --run-id "$run_id" --revision "$revision" --split validation --limit 1 \
  --adapter "$out/checkpoint-3" --output-dir "$after"
python -m grpo.src.compare_evaluations "$before" "$after"

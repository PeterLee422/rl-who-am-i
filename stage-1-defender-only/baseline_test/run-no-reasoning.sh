#!/bin/sh
set -eu

cd "$(dirname "$0")/../.."
game_dir=stage-1-defender-only/environment-test
run_dir=$(mktemp -d "$game_dir/no-reasoning-XXXXXX")
echo "결과 디렉토리: $PWD/$run_dir"

status=0
for model in exaone-4.0-1.2b qwen3:1.7b-q8_0 exaone3.5:7.8b qwen3:8b qwen3.5:9b
do
    name=$(printf '%s' "$model" | tr ':' '-')
    echo "대전 시작: $model"
    if uv run --locked --extra environment-test --extra rag --extra keyword-knowledge \
        python stage-1-defender-only/baseline_test/play_game.py \
        --attacker-model "$model" --defender-model "$model" \
        --no-reasoning --max-attempts 4 --num-ctx 8192 \
        > "$run_dir/$name.tmp" 2> "$run_dir/$name.log"
    then
        mv "$run_dir/$name.tmp" "$run_dir/$name.json"
        echo "저장 완료: $run_dir/$name.json"
    else
        status=1
        echo "실행 실패: $model ($run_dir/$name.log)" >&2
        cat "$run_dir/$name.log" >&2
    fi
done
exit "$status"

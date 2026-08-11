#!/usr/bin/env bash
set -uo pipefail

if (( $# != 4 )); then
    echo "usage: $0 LLAMA_MTMD_CLI BACKBONE MMPROJ FIXTURE_DIR" >&2
    exit 2
fi

cli=$1
backbone=$2
mmproj=$3
fixtures=$4
prompt='Answer with exactly one lowercase word: what is the rectangle color?'
labels=(red green blue yellow purple orange black white pink cyan)
passed=0
failed=0

run_case() {
    local kind=$1
    local label=$2
    local media=$3
    local started output elapsed
    started=$(date +%s%3N)
    if output=$("$cli" -m "$backbone" --mmproj "$mmproj" --image "$media" \
        -p "$prompt" -n 8 --temp 0 -c 8192 2>&1); then
        elapsed=$(( $(date +%s%3N) - started ))
        if grep -Eq "^[[:space:]]*${label}[[:space:]]*$" <<<"$output"; then
            printf 'PASS %-5s %-7s %5d ms\n' "$kind" "$label" "$elapsed"
            ((passed+=1))
            return
        fi
    else
        elapsed=$(( $(date +%s%3N) - started ))
    fi
    printf 'FAIL %-5s %-7s %5d ms\n' "$kind" "$label" "$elapsed"
    printf '%s\n' "$output" | tail -n 20
    ((failed+=1))
}

for index in "${!labels[@]}"; do
    printf -v prefix '%02d' "$index"
    run_case image "${labels[$index]}" "$fixtures/images/${prefix}_${labels[$index]}.png"
    video=$(find "$fixtures/videos-short" -maxdepth 1 -type f -name "${prefix}_${labels[$index]}_*.mp4" -print -quit)
    run_case video "${labels[$index]}" "$video"
done

printf 'SUMMARY passed=%d failed=%d backbone=%s mmproj=%s\n' \
    "$passed" "$failed" "$(basename "$backbone")" "$(basename "$mmproj")"
(( failed == 0 ))

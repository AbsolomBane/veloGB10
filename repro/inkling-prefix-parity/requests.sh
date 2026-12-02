#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for pair in 'cold-1 continuation' 'cold-2 continuation' 'seed seed' 'ram continuation'; do
    read -r label file <<<"$pair"
    curl -fsS -H 'Content-Type: application/json' --data-binary "@$file.json" \
      http://127.0.0.1:18391/v1/chat/completions > "$label.sse"
done

#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

PORT=${PORT:-5173}
echo "前端静态服务: http://localhost:${PORT}"
exec python3 -m http.server "${PORT}"

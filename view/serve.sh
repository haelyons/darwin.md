#!/bin/bash
# serve.sh: view/dist/ on this machine's tailnet address only, port $PORT (8091).
cd "$(dirname "$0")/dist" && exec python3 -m http.server "${PORT:-8091}" --bind "$(tailscale ip -4)"

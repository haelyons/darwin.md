#!/bin/bash
# pipeline.sh [op ...]: the operations named (every operation when none is), in order, then the upload to the
# dataset. Stops at the first failure.
set -eo pipefail
cd "$(dirname "$0")" && source ~/venv/bin/activate && mkdir -p logs && export HF_HUB_ENABLE_HF_TRANSFER=1
for s in ${@:-s_checks s_latents s_behaviour s_interchange s_trace s_positions s_heads s_merits s_knowing s_training s_formation}; do python -m scripts.$s 2>&1 | tee logs/$s.out; done
python -m darwin.data

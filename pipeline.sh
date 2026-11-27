#!/bin/bash
# pipeline.sh: every operation in order, then the upload to the dataset. Stops at the first failure.
set -eo pipefail
cd "$(dirname "$0")" && source ~/venv/bin/activate && mkdir -p logs
for s in s_checks s_behaviour; do python -m scripts.$s 2>&1 | tee logs/$s.out; done
python -m darwin.data

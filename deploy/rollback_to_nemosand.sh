#!/usr/bin/env bash
# 1-command atomic rollback from hy41-flash.service (:18085) back to nemosand.service (:18085)
set -euo pipefail

WORK_ROOT="/home/rna4219/llm/hy4-engram-ssd"
systemctl --user stop hy41-flash.service 2>/dev/null || true
docker rm -f -v hy41-resident-18085 >/dev/null 2>&1 || true
exec /usr/bin/bash "${WORK_ROOT}/scripts/restore_nemosand.sh"

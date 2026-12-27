"""Auto-installs Hy4.1 Engram SSD offload hooks into spawned vLLM worker subprocesses when HY4_SSD_ENABLE=1."""

import os

if os.environ.get("HY4_SSD_ENABLE", "").strip() == "1":
    import hy4_engram_ssd.vllm_patch as _hy4_patch

    _hy4_patch.install()

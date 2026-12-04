"""Credential presence and local runtime checks without exposing secret values."""

import os
import shutil
from pathlib import Path


def readiness_report() -> dict:
    purposes = {
        "HF_TOKEN": "Model access and competition artifact upload",
        "MODAL_TOKEN_ID": "Modal GPU access",
        "MODAL_TOKEN_SECRET": "Modal GPU access",
        "WHITECIRCLE_API_KEY": "Optional White Circle trajectory scoring",
        "OPENROUTER_API_KEY": "Optional hosted generation and judging",
    }
    return {
        "offline_foundation_requires_secrets": False,
        "gpu_device_present": Path("/dev/nvidiactl").exists(),
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "credentials": {
            name: {"present": bool(os.environ.get(name)), "purpose": purpose} for name, purpose in purposes.items()
        },
        "non_secret_settings": [
            "Hugging Face namespace",
            "White Circle environment ID",
            "GPU credit allocation and limits",
        ],
    }

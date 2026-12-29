# Minimal stand-in for vllm.logger, used only when vLLM is not installed.
import logging


def init_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)

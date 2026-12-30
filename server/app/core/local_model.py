"""One model contract shared by the server and desktop installer.

The window's program holds no other part of the server, so nothing of it is imported here.
"""
import re
from dataclasses import dataclass, field

# What every PC uses unless the user chooses another one: a quarter of the time of Hy-MT3 7B, with more mistakes.
DEFAULT_OLLAMA_MODEL = "hy-mt3:1.8b-q4_k_m"
HY_MT_LABEL = "Hy-MT3 7B IQ3_S"
HY_MT_QUANTIZATION = "IQ3_S"
# The weights come from a third party's repository, so only the exact file that
# was compared is accepted.
HY_MT_SHA256 = "eb0a6b0226494593faeff0575fb1675fd1880694b3268244c1e960b50089a28c"

# Tencent's chat template, the same for Hy-MT2-7B and Hy-MT3-7B. Rewritten here for Ollama
# (Copyright (C) 2026 Tencent, Apache License 2.0, see THIRD_PARTY_NOTICES.md).
# Register our own stable alias so HF bridge template changes cannot silently
# replace the dialogue format tested by this application.
HY_MT_TEMPLATE = (
    '{{- $hasHead := true }}{{- range $i, $_ := .Messages }}'
    '{{- if and (eq $i 0) (eq .Content "") }}{{- $hasHead = false }}{{- end }}'
    '{{- if eq .Role "system" }}<|startoftext|>{{ .Content }}<|extra_4|>'
    '{{- else if eq .Role "user" }}{{- if not (and (eq $i 1) $hasHead) }}<|startoftext|>{{- end }}'
    '{{ .Content }}<|extra_0|>{{- else if eq .Role "assistant" }}{{ .Content }}<|eos|>'
    '{{- end }}{{- end }}'
)
HY_MT_CONFIG = {
    "model_format": "gguf", "model_family": "hunyuan-dense", "model_families": ["hunyuan-dense"],
    "model_type": "7.5B", "file_type": HY_MT_QUANTIZATION, "architecture": "amd64", "os": "linux",
}
HY_MT_STOPS = ["<|eos|>", "<|startoftext|>", "<|extra_4|>", "<|extra_0|>"]


@dataclass(frozen=True)
class LocalModel:
    """``sha256`` names the only file that is accepted under this ``name``."""

    name: str
    label: str
    sha256: str
    template: str
    config: dict = field(hash=False)
    stops: list[str] = field(hash=False)

    @property
    def quantization(self) -> str:
        return self.config["file_type"]


# Tencent's own file for PCs with little or no GPU memory: 1.5 instead of 3.6 GB.
# The smaller Hy-MT3 has a dialogue format of its own.
SMALL_MODEL = LocalModel(
    DEFAULT_OLLAMA_MODEL, "Hy-MT3 1.8B Q4_K_M", "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942",
    '<｜hy_begin▁of▁sentence｜>{{- range .Messages }}'
    '{{- if eq .Role "system" }}{{ .Content }}<｜hy_place▁holder▁no▁3｜>'
    '{{- else if eq .Role "user" }}<｜hy_User｜>{{ .Content }}<｜hy_Assistant｜>'
    '{{- else if eq .Role "assistant" }}{{ .Content }}<｜hy_place▁holder▁no▁2｜>{{- end }}{{- end }}',
    {**HY_MT_CONFIG, "model_type": "1.8B", "file_type": "Q4_K_M"},
    ["<｜hy_place▁holder▁no▁2｜>", "<｜hy_User｜>"],
)
# Larger and more accurate, for those who ask for it.
LARGE_MODEL = LocalModel("hy-mt3:7b-iq3_s", HY_MT_LABEL, HY_MT_SHA256, HY_MT_TEMPLATE, HY_MT_CONFIG, HY_MT_STOPS)
LOCAL_MODELS = {model.sha256: model for model in (SMALL_MODEL, LARGE_MODEL)}

# A model that the user brought. The first part is the family, which decides how it is asked, and the
# last is the beginning of a SHA-256, so that another file never answers under the same name.
OWN_MODEL_NAME = re.compile(r"(?:own|hy-mt3):[a-z0-9][a-z0-9._-]{0,79}-[0-9a-f]{8}")


def is_hy_mt(model: str) -> bool:
    return model.lower().startswith(("hy-mt2:", "hf.co/tencent/hy-mt2-7b-gguf:")) or is_hy_mt3(model)


def is_hy_mt3(model: str) -> bool:
    return model.lower().startswith(("hy-mt3:", "hf.co/mradermacher/hy-mt3-7b-i1-gguf:"))

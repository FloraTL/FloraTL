"""Models the user brings: a GGUF file on Hugging Face or on this PC.

This only finds out what a file is. The user reads its license and decides; nothing
is downloaded here except the first bytes of a file, which tell what it holds.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import BinaryIO
from urllib.parse import quote, unquote, urlsplit

from components import Component

HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
HEAD_BYTES = 65536
# Parts of a model, or files beside one, that cannot translate alone.
NOT_ALONE = re.compile(r"-\d{5}-of-\d{5}\.gguf$|mmproj|imatrix|(^|[/_.-])(mtp|draft)[/_.-]", re.I)
# The size of the values in a GGUF file by the number of their type.
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TEXT, LIST = 8, 9


class OwnModelError(ValueError):
    """``code`` has its text in locales."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class Found:
    """What the user may choose from, and where it comes from."""

    title: str
    page: str = ""
    licence: str = ""
    chosen: str = ""
    files: list[dict] = field(default_factory=list)


def read_address(text: str) -> tuple[str, str]:
    """The repository, and the file or quantization when the address has one."""
    text = text.strip().removeprefix("ollama run ").strip()
    if "://" not in text and text.split("/")[0].lower() in HOSTS:
        text = "https://" + text
    if "://" in text:
        address = urlsplit(text)
        if address.scheme != "https" or (address.hostname or "").lower() not in HOSTS:
            raise OwnModelError("model_address")
        text = unquote(address.path).strip("/")
    parts = text.split("/")
    file = "/".join(parts[4:]) if len(parts) > 4 and parts[2] in ("blob", "resolve") else ""
    repository, _, quantization = "/".join(parts[:2]).partition(":")
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repository, re.ASCII):
        raise OwnModelError("model_address")
    return repository, file or quantization


def _open(url: str, headers: dict[str, str] | None = None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Floranslate", **(headers or {})}), timeout=20)


def find(text: str) -> Found:
    """Ask Hugging Face which files a repository has."""
    repository, wanted = read_address(text)
    try:
        with _open(f"https://huggingface.co/api/models/{repository}?blobs=true") as answer:
            about = json.load(answer)
    except urllib.error.HTTPError as error:
        raise OwnModelError("model_missing" if error.code in (401, 403, 404) else "model_unreachable") from error
    except (OSError, ValueError) as error:
        raise OwnModelError("model_unreachable") from error
    if about.get("gated") or about.get("private"):
        raise OwnModelError("model_gated")
    commit = str(about["sha"])
    files = [
        {"name": item["rfilename"], "size": item["lfs"]["size"], "sha256": item["lfs"]["sha256"],
         "url": f"https://huggingface.co/{repository}/resolve/{commit}/{quote(item['rfilename'])}"}
        for item in about.get("siblings", [])
        if item["rfilename"].lower().endswith(".gguf") and item.get("lfs") and not NOT_ALONE.search(item["rfilename"])
    ]
    if not files:
        raise OwnModelError("model_no_gguf")
    files.sort(key=lambda item: item["size"])
    licence = (about.get("cardData") or {}).get("license") or next((tag[8:] for tag in about.get("tags", []) if tag.startswith("license:")), "")
    named = [item for item in files if wanted and wanted.lower() in item["name"].lower()]
    if wanted and not named:
        raise OwnModelError("model_no_gguf")
    usual = [item for item in files if "q4_k_m" in item["name"].lower()]
    return Found(repository, f"https://huggingface.co/{repository}", ", ".join(licence) if isinstance(licence, list) else str(licence),
                 (named or usual or files)[0]["name"], files)


def from_file(path: Path) -> Found:
    return Found(path.name, chosen=path.name, files=[{"name": path.name, "size": path.stat().st_size, "sha256": "", "url": path.resolve().as_uri()}])


def read_head(stream: BinaryIO) -> dict[str, str]:
    """The texts at the beginning of a GGUF file, up to the end of what is there. The architecture comes first."""
    def number(kind: str) -> int:
        data = stream.read(struct.calcsize(kind))
        return struct.unpack("<" + kind, data)[0]

    def text() -> str:
        length = number("Q")
        data = stream.read(min(length, HEAD_BYTES))
        if len(data) < length:
            raise EOFError
        return data.decode("utf-8", "replace")

    if stream.read(4) != b"GGUF" or number("I") not in (2, 3):
        raise OwnModelError("model_not_gguf")
    number("Q")
    found: dict[str, str] = {}
    try:
        for _ in range(number("Q")):
            key, kind = text(), number("I")
            if kind == TEXT:
                found[key] = text()
            elif kind == LIST:
                inside, count = number("I"), number("Q")
                if inside == TEXT:
                    for _ in range(count):
                        text()
                else:
                    stream.read(min(SIZES[inside] * count, HEAD_BYTES))
            else:
                stream.read(SIZES[kind])
    except (EOFError, KeyError, struct.error):
        pass  # The beginning of the file ends here.
    return found


def _head(url: str) -> bytes:
    try:
        with _open(url, {"Range": f"bytes=0-{HEAD_BYTES - 1}"}) as answer:
            return answer.read(HEAD_BYTES)
    except OSError as error:
        raise OwnModelError("model_unreachable") from error


def _family(head: dict[str, str], file: str) -> str:
    """Hy-MT3, which the app has a way of asking for, or any other: those are tried out by the engine."""
    architecture = head.get("general.architecture", "")
    if not architecture or architecture == "clip" or "bert" in architecture:
        raise OwnModelError("model_not_text")
    called = f"{head.get('general.name', '')} {file}".lower()
    return "hy-mt3" if architecture == "hunyuan-dense" and re.search(r"hy[-_ ]?mt", called) else "own"


def component(found: Found, file: str, head: Callable[[str], bytes] = _head) -> tuple[Component, dict]:
    """What to install, and what to remember about it."""
    item = next((item for item in found.files if item["name"] == file), None)
    if item is None:
        raise OwnModelError("model_missing")
    beginning = head(item["url"])
    family = _family(read_head(BytesIO(beginning)), file)
    # The checksum of a file on this PC takes a while and is known only later.
    short = (item["sha256"] or hashlib.sha256(beginning + str(item["size"]).encode()).hexdigest())[:8]
    label = Path(file).stem
    slug = re.sub(r"[^a-z0-9._-]+", "-", label.lower()).strip("-._")[:70] or "model"
    made = Component(f"{family}:{slug}-{short}", "", "own", item["url"], item["size"], item["sha256"], "translator")
    return made, {"label": label, "source": found.page, "licence": found.licence, "bytes": item["size"]}

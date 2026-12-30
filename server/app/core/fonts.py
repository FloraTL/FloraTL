"""Fonts for the translations. They stay in the program's data folder and are not installed in Windows."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from app.core.font_file import FontFile, read_font
from app.core.interface import say
from app.core.languages import LANGUAGES

logger = logging.getLogger(__name__)
LARGEST = 30_000_000
# The usual letters are of this weight, and of the lighter one without "bold".
BOLD, PLAIN = 600, 400


@dataclass(frozen=True)
class Source:
    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Recommended:
    """A font from github.com/google/fonts. Its licence there and the one written in the file were both read."""
    id: str
    name: str
    copyright: str
    files: tuple[Source, ...]
    licence: Source


# Only fonts under the SIL Open Font License 1.1, which allows any use and passing the unchanged file on.
LICENCE = "OFL 1.1"
ORIGIN = "https://raw.githubusercontent.com/google/fonts/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl/"
RECOMMENDED = {font.id: font for font in (
    Recommended("do-hyeon", "Do Hyeon", "Copyright 2018 The Do Hyeon Project Authors", (
        Source("dohyeon/DoHyeon-Regular.ttf", 879_764, "35644be7f28e0a68a447b1f7af351dcde5674b870f24f7b5f43e26d00b4ab653"),
    ), Source("dohyeon/OFL.txt", 4_347, "de5ff32211a4340b01477af39ee339d639438955e409f79b666d4b9207f3c92c")),
    Recommended("jua", "Jua", "Copyright 2018 The BM JUA Project Authors", (
        Source("jua/Jua-Regular.ttf", 2_119_352, "769677aef240bfc3b9965f2b50748075bff885e6c6992fc591a3fb268279f898"),
    ), Source("jua/OFL.txt", 4_342, "44a7c6e4c5572392ae122d3b1d8c6ba6fd640a7797e675384585d947f2773e3c")),
    Recommended("gaegu", "Gaegu", "Copyright 2018 The Gaegu Project Authors", (
        Source("gaegu/Gaegu-Regular.ttf", 3_165_816, "aa52c98336f7c62e2896fc8b12b56a75d5b476d88a2f104b0980f4f7ce0adfc3"),
        Source("gaegu/Gaegu-Bold.ttf", 2_962_664, "cc38a4af9506a45254d1ce07c589ec473d9e5f0be319e5a77b17c214903f8c1c"),
    ), Source("gaegu/OFL.txt", 4_344, "53a9ce47085d9fef613c7ecb3730dc80d25962510bbea231b89564f58240f251")),
    Recommended("gowun-dodum", "Gowun Dodum", "Copyright 2021 The Gowun Dodum Project Authors", (
        Source("gowundodum/GowunDodum-Regular.ttf", 7_229_088, "a6e457933227483a11758fd0947bc74422a106d46f0bf057fdaa5af94a30067d"),
    ), Source("gowundodum/OFL.txt", 4_395, "a7c73f9521cd646bbdfb6684c99a62311bbd7bce11898dc11ef0b3c69eda1aca")),
    Recommended("black-han-sans", "Black Han Sans", "Copyright 2015 The Black Han Sans Project Authors", (
        Source("blackhansans/BlackHanSans-Regular.ttf", 998_424, "31960809284026681774a8e52dc19ebcad26cf69b0ad9d560f288296fbb52739"),
    ), Source("blackhansans/OFL.txt", 4_399, "c324192c8b3a988bae45a9a7e4ac1258b684739003bda114e0523423440457c9")),
    Recommended("nanum-pen-script", "Nanum Pen Script", "Copyright 2010 NHN Corporation", (
        Source("nanumpenscript/NanumPenScript-Regular.ttf", 3_201_664, "6f0d1ab29c7894010dc88831fb7a0a51edb79136e450344183de5b1a8b52bd43"),
    ), Source("nanumpenscript/OFL.txt", 4_534, "eeacf16032901d0ed0456876ec77b8f0fda6b3fecec7d972f8543eb602e6c30f")),
    Recommended("noto-sans-kr", "Noto Sans KR", "Copyright 2014-2021 Adobe", (
        Source("notosanskr/NotoSansKR%5Bwght%5D.ttf", 10_414_588, "194018e6b2b293a7964f037b25c0249ce1418bc9ab3c971060a03aa57861e252"),
    ), Source("notosanskr/OFL.txt", 4_388, "1c05c68c34f9708415aada51f17e1b0092d2cea709bf4a94cd38114f9e73d7d9")),
)}


class FontProblem(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _download(source: Source) -> bytes:
    try:
        with urllib.request.urlopen(ORIGIN + source.path, timeout=30) as answer:
            data = answer.read(source.size + 1)
    except OSError as exc:
        raise FontProblem("offline", say("font.offline")) from exc
    if len(data) != source.size or hashlib.sha256(data).hexdigest() != source.sha256:
        raise FontProblem("changed", say("font.changed"))
    return data


class FontStore:
    def __init__(self, folder: Path):
        self.folder = folder
        self._list = folder / "fonts.json"
        self._lock = threading.Lock()

    def _entries(self) -> list[dict]:
        try:
            entries = json.loads(self._list.read_text(encoding="utf-8"))
            return [entry for entry in entries if all((self.folder / file["name"]).is_file() for file in entry["files"])]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            logger.warning("The list of fonts cannot be read")
            return []

    def _store(self, entries: list[dict]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = self._list.with_suffix(".tmp")
        temporary.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self._list)

    def list(self) -> list[dict]:
        """Fonts that are here, then recommended ones that are not."""
        entries = self._entries()
        here = {entry["id"] for entry in entries}
        return [{**entry, "here": True} for entry in entries] + [
            {"id": font.id, "kind": "recommended", "name": font.name, "licence": f"{LICENCE} · {font.copyright}",
             "size": sum(file.size for file in font.files), "here": False}
            for font in RECOMMENDED.values() if font.id not in here]

    def _keep(self, data: bytes, font: FontFile) -> dict:
        key = hashlib.sha256(data).hexdigest()[:32]
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{key}.font"
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        return {"name": path.name, "key": key, "weights": list(font.weights)}

    def _add(self, entry: dict) -> dict:
        self._store([entry, *(other for other in self._entries() if other["id"] != entry["id"])])
        return entry

    def get(self, name: str) -> dict:
        """Download a recommended font together with its licence."""
        font = RECOMMENDED.get(name)
        if font is None:
            raise FontProblem("unknown", "Not a recommended font")
        parts, licence = [_download(file) for file in font.files], _download(font.licence)
        with self._lock:
            files = [self._keep(data, read_font(data)) for data in parts]
            (self.folder / f"{font.id}-OFL.txt").write_bytes(licence)
            return self._add({"id": font.id, "kind": "recommended", "name": font.name, "size": sum(map(len, parts)),
                              "licence": f"{LICENCE} · {font.copyright}", "missing": read_font(parts[0]).missing_syllables, "files": files})

    def add_file(self, data: bytes) -> dict:
        if len(data) > LARGEST:
            raise FontProblem("too_large", say("font.tooLarge"))
        try:
            font = read_font(data)
        except ValueError as exc:
            raise FontProblem("damaged", say("font.damaged")) from exc
        if font.installed_only:
            raise FontProblem("installed_only", say("font.installedOnly"))
        with self._lock:
            file = self._keep(data, font)
            style = "" if font.style in ("", "Regular") else f" {font.style}"
            return self._add({"id": file["key"], "kind": "file", "name": font.family + style, "size": len(data),
                              "licence": font.licence[:200], "missing": font.missing_syllables, "files": [file]})

    def add_installed(self, family: str) -> dict:
        """A font of Windows, which Chrome finds by its name."""
        family = family.strip()
        if not family or len(family) > 100 or any(letter in family for letter in "\"\\;{}<>\r\n"):
            raise FontProblem("unknown", "Not the name of a font")
        name = "windows-" + hashlib.sha256(family.encode()).hexdigest()[:24]
        with self._lock:
            return self._add({"id": name, "kind": "installed", "name": family, "size": 0, "licence": "", "missing": 0, "files": []})

    def remove(self, name: str) -> None:
        with self._lock:
            entries = self._entries()
            left = [entry for entry in entries if entry["id"] != name]
            self._store(left)
            used = {file["name"] for entry in left for file in entry["files"]}
            for entry in entries:
                if entry["id"] == name:
                    for file in {file["name"] for file in entry["files"]} - used:
                        (self.folder / file).unlink(missing_ok=True)
            if name in RECOMMENDED:
                (self.folder / f"{name}-OFL.txt").unlink(missing_ok=True)

    def file(self, key: str) -> Path | None:
        return next((self.folder / file["name"] for entry in self._entries() for file in entry["files"] if file["key"] == key), None)

    def letters(self, reading: dict[str, object]) -> dict[str, object]:
        """How Chrome draws the translations with these settings."""
        entry = next((entry for entry in self._entries() if entry["id"] == reading["font"]), None)
        wanted = BOLD if reading["fontBold"] else PLAIN
        language = LANGUAGES[str(reading["targetLanguage"])]
        letters: dict[str, object] = {"usual": language.font, "language": language.html or language.code, "key": "", "family": "", "weights": "", "weight": wanted, "scale": int(str(reading["fontScale"])) / 100}
        if entry is None:
            return letters
        if not entry["files"]:
            return {**letters, "family": entry["name"]}
        nearest = {file["key"]: max(file["weights"][0], min(wanted, file["weights"][1])) for file in entry["files"]}
        file = min(entry["files"], key=lambda file: abs(nearest[file["key"]] - wanted))
        low, high = file["weights"]
        return {**letters, "key": file["key"], "weight": nearest[file["key"]], "weights": str(low) if low == high else f"{low} {high}"}

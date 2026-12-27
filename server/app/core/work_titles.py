"""What the title of a page tells about the work it belongs to."""
from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlsplit

_NUMBER = r'[0-9０-９]+(?:[.．\-－–][0-9０-９]+)?'
_KANJI_NUMBER = rf'(?:{_NUMBER}|[一二三四五六七八九十百]+)'
_UNIT = r'(?:話|巻|章|回|화|권|장|회)'
_CHAPTER = re.compile(
    rf'[【\[(（「]?\s*(?:[第제]\s*{_KANJI_NUMBER}\s*{_UNIT}|{_NUMBER}\s*{_UNIT}|(?:chapter|episode|ep\.?|ch\.|vol\.|#)\s*{_NUMBER}\b)'
    r'\s*(?:[前中後]編|[①-⑳])?\s*[】\])）」]?', re.IGNORECASE)
_PAGE = re.compile(r'[(\[]?\s*\d+\s*/\s*\d+\s*[)\]]?')
_SITE = re.compile(r'\s*[｜|]\s*')


def without_chapter(title: str) -> str:
    """The title as it is on every chapter's page."""
    kept = re.sub(r'\s+', ' ', _CHAPTER.sub(' ', _PAGE.sub(' ', title))).strip(' -–—:：')
    return kept or title.strip()


def title_key(address: str, title: str) -> str:
    """Where a site's pages with this title are remembered; empty without a site."""
    host, name = urlsplit(address).hostname, without_chapter(title)
    return f'title:{host}|{name.casefold()}' if host and len(name) > 1 else ''


def short_titles(titles: Iterable[str]) -> dict[str, str]:
    """Titles without chapter and site names, as long as they stay different."""
    whole = {title: without_chapter(title) for title in titles}
    first = {title: _SITE.split(name)[0].strip() or name for title, name in whole.items()}
    # Some sites put their own name first; then only the whole title tells works apart.
    names: dict[str, set[str]] = {}
    for title, name in first.items():
        names.setdefault(name, set()).add(whole[title])
    return {title: name if len(names[name]) == 1 else whole[title] for title, name in first.items()}

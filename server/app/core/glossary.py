from __future__ import annotations

import json
import hashlib
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.kana import hiragana, kana_to_hangul, katakana, romaji, spellings, unvoiced
from app.core.names import find_names, is_called, is_kanji, latin_names_in, names_in
from app.core.reading_settings import TARGET_LANGUAGES
from app.core.work_titles import short_titles, title_key

AUTOMATIC_WORKS = 200
TABLES = {'works': 'id', 'bindings': 'work_id', 'names': 'work_id', 'sightings': 'work_id', 'spellings': 'work_id'}
# The names table holds the Korean spelling, which readings can propose by
# themselves. The other languages have a table of their own, so that an earlier
# version still opens the file, and hold only what the user decided.
KOREAN = 'ko'
OTHER_LANGUAGES = tuple(language for language in TARGET_LANGUAGES if language != KOREAN)
# Of two decisions about one name, the stronger one stays.
STRENGTH = {'candidate': 0, 'rejected': 1, 'confirmed': 2}


def clean_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        if parts.scheme not in ('http', 'https') or not parts.hostname or parts.username or parts.password:
            return ''
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip('/') or '/', '', ''))
    except ValueError:
        return ''


class WorkContext(BaseModel):
    url: str = Field(default='', max_length=2048)
    canonical_url: str = Field(default='', max_length=2048)
    series_url: str = Field(default='', max_length=2048)
    title: str = Field(default='', max_length=300)
    # The address had a query or fragment, which is removed before it is sent.
    partial_url: bool = False

    @field_validator('url', 'canonical_url', 'series_url')
    @classmethod
    def normalize_url(cls, value):
        return clean_url(value)


class NameEntry(BaseModel):
    source_text: str = Field(min_length=1, max_length=80)
    reading: str = Field(default='', max_length=100)
    target_text: str = Field(default='', max_length=100)
    status: str = Field(default='confirmed', pattern='^(confirmed|candidate|rejected)$')
    locked: bool = True
    confidence: float = Field(default=1, ge=0, le=1)
    source_kind: str = Field(default='manual', pattern='^(manual|furigana)$')
    # Every reading seen, most frequent first, when there is more than one.
    conflicts: list[str] = Field(default_factory=list, max_length=100)
    # Spellings proposed by the translation model. Shown, never applied.
    suggestions: list[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode='after')
    def valid_entry(self):
        if not self.source_text or (self.status == 'confirmed' and not self.target_text):
            raise ValueError('확정할 인명에는 원문과 번역할 표기가 필요합니다.')
        return self

    @field_validator('source_text', 'target_text', 'reading')
    @classmethod
    def plain_text(cls, value):
        value = value.strip()
        if '\n' in value or '\r' in value or any(ord(c) < 32 for c in value):
            raise ValueError('이름에는 줄바꿈이나 제어 문자를 사용할 수 없습니다.')
        return value


def binding_key(context: WorkContext) -> str:
    # Only known series paths may collapse chapter URLs. Unknown viewers bind
    # to the exact page until a user supplies their series page.
    if context.series_url:
        return context.series_url
    for value in (context.canonical_url, context.url):
        if not value:
            continue
        parts = urlsplit(value)
        if parts.hostname in {'comic-walker.com', 'www.comic-walker.com'}:
            match = re.match(r'(/detail/[^/]+)(?:/|$)', parts.path)
            if match:
                return urlunsplit((parts.scheme, parts.netloc, match[1], '', ''))
    return context.canonical_url or context.url


def automatic_key(context: WorkContext) -> str:
    """Address under which names are remembered without the user's help."""
    key = binding_key(context)
    if context.series_url or not context.url:
        return key
    if key != context.url and urlsplit(key).path in ('', '/'):
        # Some viewers name their front page as the canonical address of every work.
        key = context.url
    if context.partial_url:
        # Works may differ only in the removed part; the title tells them apart.
        title = re.sub(r'[(\[]?\s*\d+\s*/\s*\d+\s*[)\]]?', '', context.title).strip()
        key = f'{key}|{title}'
    return key


def _count_lost_marks(votes):
    """Add the votes for みやき to those for みやぎ, and the like.

    Tiny ruby often loses its voicing marks but hardly ever gains one, so the
    reading with more marks wins unless it was seen much more rarely.
    """
    totals = {reading: score for reading, score, _ in votes}
    best = {reading: confidence for reading, _, confidence in votes}
    for reading, score, _ in votes:
        marks = sum(a != b for a, b in zip(reading, unvoiced(reading)))
        for other, other_score, _ in votes:
            fewer = sum(a != b for a, b in zip(other, unvoiced(other))) < marks
            if fewer and unvoiced(other) == unvoiced(reading) and score >= .3 * other_score:
                totals[reading] += other_score
    return sorted(((reading, total, best[reading]) for reading, total in totals.items()), key=lambda vote: (-vote[1], vote[0]))


class NameGlossaryStore:
    def __init__(self, path: Path):
        self.path = path
        # When the window changed names last. An open page asks for it.
        self.changed_at = 0.0
        # The works as they were before the window's last change. Never on the
        # disk, so that a deleted work is really gone after a restart.
        self._before: dict | None = None

    @contextmanager
    def db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS works(id TEXT PRIMARY KEY, title TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0);
                    CREATE TABLE IF NOT EXISTS bindings(key TEXT PRIMARY KEY, work_id TEXT NOT NULL REFERENCES works(id) ON DELETE CASCADE);
                    CREATE TABLE IF NOT EXISTS names(work_id TEXT NOT NULL REFERENCES works(id) ON DELETE CASCADE, source TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(work_id, source));
                    CREATE TABLE IF NOT EXISTS sightings(work_id TEXT NOT NULL REFERENCES works(id) ON DELETE CASCADE, source TEXT NOT NULL, place TEXT NOT NULL, reading TEXT NOT NULL, confidence REAL NOT NULL, sentence TEXT NOT NULL DEFAULT '', PRIMARY KEY(work_id, source, place, reading));
                    CREATE TABLE IF NOT EXISTS different_works(key TEXT PRIMARY KEY);
                    CREATE TABLE IF NOT EXISTS spellings(work_id TEXT NOT NULL REFERENCES works(id) ON DELETE CASCADE, source TEXT NOT NULL, language TEXT NOT NULL, text TEXT NOT NULL, PRIMARY KEY(work_id, source, language));
                ''')
                self._upgrade(db)
                yield db
        finally:
            db.close()

    @staticmethod
    def _upgrade(db):
        columns = {row[1] for row in db.execute('PRAGMA table_info(works)')}
        if 'automatic' not in columns:
            db.execute('ALTER TABLE works ADD COLUMN automatic INTEGER NOT NULL DEFAULT 0')
        if 'used_at' not in columns:
            db.execute('ALTER TABLE works ADD COLUMN used_at REAL NOT NULL DEFAULT 0')
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='observations'").fetchone():
            # Up to 0.3.4 only the different readings were kept, without a count.
            db.execute("INSERT OR IGNORE INTO sightings SELECT work_id, source, 'earlier', reading, .6, '' FROM observations")
            db.execute('DROP TABLE observations')

    def list(self):
        with self.db() as db:
            return [dict(row) for row in db.execute('SELECT * FROM works ORDER BY title')]

    def recent(self, limit, language=KOREAN):
        """The works translated last, with how many names each has."""
        with self.db() as db:
            works = [dict(row) for row in db.execute('''
                SELECT id, title, automatic, used_at,
                    (SELECT COUNT(*) FROM names WHERE work_id=works.id AND json_extract(payload, '$.status')='confirmed') AS confirmed,
                    (SELECT COUNT(*) FROM names WHERE work_id=works.id AND json_extract(payload, '$.status')='candidate') AS candidates
                FROM works ORDER BY used_at DESC, rowid DESC''')]
            if language != KOREAN:
                for work in works:
                    statuses = [entry['status'] for entry in self._in_language(db, self._get(db, work['id']), language)]
                    work['confirmed'], work['candidates'] = statuses.count('confirmed'), statuses.count('candidate')
            addresses: dict[str, list[str]] = {}
            for key, work_id in db.execute('SELECT key, work_id FROM bindings'):
                addresses.setdefault(work_id, []).append(key)
            different = {row[0] for row in db.execute('SELECT key FROM different_works')}
        short = short_titles(work['title'] for work in works if work['automatic'])
        alike: dict[str, list[dict]] = {}
        for work in works:
            work['bindings'] = sorted(addresses.get(work['id'], []))
            work['same'] = ''
            for key in self._title_keys(work) - different:
                alike.setdefault(key, []).append(work)
            work['page_title'] = work['title']
            if work['automatic']:
                work['title'] = short[work['title']]
        for group in alike.values():
            # The question is asked about the newer ones; the one with the most decisions takes them in.
            main = max(group, key=lambda work: (work['confirmed'], work['candidates'], -work['used_at']))
            for work in group:
                if work is not main:
                    work['same'] = main['id']
        return works[:limit]

    @staticmethod
    def _title_keys(work) -> set[str]:
        """Where pages with the title of this work are remembered, on each of its sites."""
        return {key for address in work['bindings'] if not address.startswith('title:') for key in [title_key(address, work['title'])] if key}

    def get(self, work_id):
        with self.db() as db:
            return self._get(db, work_id)

    def _get(self, db, work_id):
        row = db.execute('SELECT * FROM works WHERE id=?', (work_id,)).fetchone()
        if row is None:
            raise KeyError('작품을 찾을 수 없습니다.')
        result = dict(row)
        result['entries'] = [json.loads(r[0]) for r in db.execute('SELECT payload FROM names WHERE work_id=? ORDER BY source', (work_id,))]
        result['bindings'] = [r[0] for r in db.execute('SELECT key FROM bindings WHERE work_id=?', (work_id,))]
        return result

    def create(self, title):
        with self.db() as db:
            return self._get(db, self._create(db, title))

    @staticmethod
    def _create(db, title, automatic=False):
        work_id = 'work-' + uuid.uuid4().hex
        db.execute('INSERT INTO works(id,title,automatic) VALUES (?,?,?)', (work_id, title, int(automatic)))
        return work_id

    def bind(self, work_id, context):
        key = binding_key(context)
        if not key:
            raise ValueError('연결할 작품 또는 페이지 주소가 필요합니다.')
        self._before = None
        with self.db() as db:
            self._get(db, work_id)
            self._take_over_automatic(db, work_id, context)
            existing = db.execute('SELECT work_id FROM bindings WHERE key=?', (key,)).fetchone()
            if existing and existing[0] != work_id:
                raise ValueError('이미 다른 작품에 연결된 주소입니다. 기존 연결을 먼저 해제하세요.')
            db.execute('INSERT OR IGNORE INTO bindings VALUES (?,?)', (key, work_id))
            page_key = binding_key(context.model_copy(update={'series_url': ''}))
            if context.series_url and page_key and page_key != key:
                existing = db.execute('SELECT work_id FROM bindings WHERE key=?', (page_key,)).fetchone()
                if existing and existing[0] != work_id:
                    raise ValueError('현재 페이지는 다른 작품에 연결되어 있습니다.')
                db.execute('INSERT OR IGNORE INTO bindings VALUES (?,?)', (page_key, work_id))
        return self.get(work_id)

    def _take_over_automatic(self, db, work_id, context):
        """Move what was learned here by itself into the work the user chose."""
        for key in {automatic_key(context), automatic_key(context.model_copy(update={'series_url': ''}))}:
            row = db.execute('SELECT id FROM works JOIN bindings ON id=work_id WHERE key=? AND automatic AND id<>?', (key, work_id)).fetchone()
            if not row:
                continue
            sources = [r[0] for r in db.execute('SELECT DISTINCT source FROM sightings WHERE work_id=?', (row[0],))]
            for table in ('names', 'spellings', 'sightings', 'bindings'):
                db.execute(f'UPDATE OR IGNORE {table} SET work_id=? WHERE work_id=?', (work_id, row[0]))
            db.execute('DELETE FROM works WHERE id=?', (row[0],))
            for source in sources:
                self._refresh(db, work_id, source)

    def resolve(self, context):
        with self.db() as db:
            return self._resolve(db, context)

    def _resolve(self, db, context):
        for key in (binding_key(context), automatic_key(context), title_key(context.url, context.title)):
            row = db.execute('SELECT work_id FROM bindings WHERE key=?', (key,)).fetchone() if key else None
            if row:
                return self._get(db, row[0])
        return None

    @staticmethod
    def _in_language(db, work, language):
        """The names of a work with what was decided for this language.

        A name nobody spelled in it waits for that, whatever its Korean spelling
        is. An empty spelling says that it is no name.
        """
        if language == KOREAN:
            return work['entries']
        decided = dict(db.execute('SELECT source, text FROM spellings WHERE work_id=? AND language=?', (work['id'], language)))
        entries = []
        for entry in work['entries']:
            text = decided.get(entry['source_text'])
            status = 'confirmed' if text else 'rejected' if text == '' or entry['status'] == 'rejected' else 'candidate'
            entries.append({**entry, 'target_text': text or '', 'status': status, 'locked': bool(text), 'suggestions': []})
        return entries

    def save(self, work_id, entry: NameEntry, language=KOREAN):
        # Undoing an earlier change would lose this one.
        self._before = None
        with self.db() as db:
            self._get(db, work_id)
            self._put(db, work_id, [entry], language)
        return self.get(work_id)

    @staticmethod
    def _put(db, work_id, entries, language=KOREAN):
        if language != KOREAN and language not in OTHER_LANGUAGES:
            raise ValueError('지원하지 않는 언어입니다.')
        for entry in entries:
            if language == KOREAN:
                db.execute('INSERT OR REPLACE INTO names VALUES (?,?,?)', (work_id, entry.source_text, json.dumps(entry.model_dump(), ensure_ascii=False)))
                continue
            # The Korean spelling stays as it is.
            blank = NameEntry(source_text=entry.source_text, status='candidate', locked=False, confidence=0)
            db.execute('INSERT OR IGNORE INTO names VALUES (?,?,?)', (work_id, entry.source_text, json.dumps(blank.model_dump(), ensure_ascii=False)))
            if entry.status == 'candidate':
                db.execute('DELETE FROM spellings WHERE work_id=? AND source=? AND language=?', (work_id, entry.source_text, language))
            else:
                db.execute('INSERT OR REPLACE INTO spellings VALUES (?,?,?,?)',
                           (work_id, entry.source_text, language, entry.target_text if entry.status == 'confirmed' else ''))
        db.execute('UPDATE works SET revision=revision+1 WHERE id=?', (work_id,))

    # What the window changes. Each change can be taken back until the next one.
    @contextmanager
    def _undoable(self, *work_ids):
        with self.db() as db:
            for work_id in work_ids:
                self._get(db, work_id)
            before = self._copy(db, work_ids)
            yield db
        self._before, self.changed_at = before, time.time()

    @staticmethod
    def _copy(db, work_ids):
        marks = ','.join('?' * len(work_ids))
        rows = {table: [dict(row) for row in db.execute(f'SELECT * FROM {table} WHERE {key} IN ({marks})', work_ids)] for table, key in TABLES.items()}
        return {'ids': work_ids, 'rows': rows, 'different': [tuple(row) for row in db.execute('SELECT key FROM different_works')]}

    def undo(self):
        before = self._before
        if before is None:
            raise ValueError('되돌릴 것이 없습니다.')
        with self.db() as db:
            db.executemany('DELETE FROM works WHERE id=?', [(work_id,) for work_id in before['ids']])
            for table, rows in before['rows'].items():
                for row in rows:
                    db.execute(f"INSERT OR REPLACE INTO {table}({','.join(row)}) VALUES ({','.join('?' * len(row))})", tuple(row.values()))
            db.execute('DELETE FROM different_works')
            db.executemany('INSERT INTO different_works VALUES (?)', before['different'])
        self._before, self.changed_at = None, time.time()

    def change(self, work_id, title='', entries=(), disconnect='', language=KOREAN):
        """Rename a work, decide on several of its names or take an address from it."""
        with self._undoable(work_id) as db:
            if title:
                db.execute('UPDATE works SET title=?, automatic=0 WHERE id=?', (title, work_id))
            if entries:
                self._put(db, work_id, entries, language)
            if disconnect:
                db.execute('DELETE FROM bindings WHERE key=? AND work_id=?', (disconnect, work_id))

    def remove(self, work_id):
        with self._undoable(work_id) as db:
            db.execute('DELETE FROM works WHERE id=?', (work_id,))

    def remove_all(self):
        with self.db() as db:
            work_ids = [row['id'] for row in db.execute('SELECT id FROM works')]
        with self._undoable(*work_ids) as db:
            db.executemany('DELETE FROM works WHERE id=?', [(work_id,) for work_id in work_ids])

    def tell_apart(self, work_id):
        """Do not ask again whether works with this title are the same."""
        with self._undoable(work_id) as db:
            db.executemany('INSERT OR IGNORE INTO different_works VALUES (?)', [(key,) for key in self._title_keys(self._get(db, work_id))])

    def merge(self, work_id, into, spellings=None, language=KOREAN):
        """Move everything of one work into another.

        ``spellings`` settles names confirmed differently in both, in this language.
        """
        if work_id == into:
            raise ValueError('같은 작품끼리는 합칠 수 없습니다.')
        with self._undoable(work_id, into) as db:
            old, kept = self._get(db, work_id), self._get(db, into)
            there = {entry['source_text']: entry for entry in kept['entries']}
            changed = []
            for entry in old['entries']:
                source = entry['source_text']
                other = there.get(source)
                if other is None or STRENGTH[entry['status']] > STRENGTH[other['status']]:
                    changed.append(NameEntry(**entry))
                elif language == KOREAN and entry['status'] == other['status'] == 'confirmed' and (spellings or {}).get(source) == entry['target_text']:
                    changed.append(NameEntry(**entry))
            self._put(db, into, changed)
            for row in db.execute('SELECT * FROM spellings WHERE work_id=?', (work_id,)).fetchall():
                there = db.execute('SELECT text FROM spellings WHERE work_id=? AND source=? AND language=?', (into, row['source'], row['language'])).fetchone()
                picked = row['language'] == language and (spellings or {}).get(row['source']) == row['text']
                # As above, a spelling is worth more than the decision that it is no name.
                if there and row['text'] and (picked or not there['text']):
                    db.execute('DELETE FROM spellings WHERE work_id=? AND source=? AND language=?', (into, row['source'], row['language']))
            for table in ('sightings', 'bindings', 'spellings'):
                db.execute(f'UPDATE OR IGNORE {table} SET work_id=? WHERE work_id=?', (into, work_id))
            # The next chapter has a new address but the same title.
            for work in (old, kept):
                for key in self._title_keys(work) if work['automatic'] else ():
                    db.execute('INSERT OR REPLACE INTO bindings VALUES (?,?)', (key, into))
            db.execute('UPDATE works SET used_at=MAX(used_at, ?) WHERE id=?', (old['used_at'], into))
            db.execute('DELETE FROM works WHERE id=?', (work_id,))
            for (source,) in db.execute('SELECT DISTINCT source FROM sightings WHERE work_id=?', (into,)).fetchall():
                self._refresh(db, into, source)

    def observe(self, work_id, hints):
        """Count readings that belong to no particular page."""
        with self.db() as db:
            self._get(db, work_id)
            self._note(db, work_id, 'unknown', hints)

    def _note(self, db, work_id, place, hints, names=(), sentence=''):
        readings: dict[tuple[str, str], float] = {(name, ''): 0.0 for name in names}
        for hint in hints:
            if hint.confidence >= .5 and kana_to_hangul(hint.reading):
                key = (hint.base_text, hiragana(hint.reading))
                readings[key] = readings.get(key, 0) + hint.confidence
        for (source, reading), confidence in readings.items():
            db.execute('INSERT OR REPLACE INTO sightings VALUES (?,?,?,?,?,?)', (work_id, source, place, reading, confidence, sentence[:200]))
        for source in {source for source, _ in readings}:
            self._refresh(db, work_id, source)

    def _refresh(self, db, work_id, source):
        """Let the readings seen so far vote on an unconfirmed name."""
        row = db.execute('SELECT payload FROM names WHERE work_id=? AND source=?', (work_id, source)).fetchone()
        old = json.loads(row[0]) if row else None
        if old and (old.get('locked') or old.get('status') != 'candidate'):
            return
        entry = self._voted(db, work_id, source)
        entry.suggestions = (old or {}).get('suggestions', [])
        if not entry.reading and old and old.get('target_text'):
            return
        payload = entry.model_dump()
        if payload != old:
            db.execute('INSERT OR REPLACE INTO names VALUES (?,?,?)', (work_id, source, json.dumps(payload, ensure_ascii=False)))
            db.execute('UPDATE works SET revision=revision+1 WHERE id=?', (work_id,))

    @staticmethod
    def _voted(db, work_id, source, page=''):
        """The name as its readings spell it, counting every page or a single one."""
        votes = db.execute("SELECT reading, SUM(confidence) AS score, MAX(confidence) FROM sightings WHERE work_id=? AND source=? AND reading<>'' AND place LIKE ? GROUP BY reading ORDER BY score DESC, reading", (work_id, source, f'{page}:%' if page else '%')).fetchall()
        votes = _count_lost_marks(votes)
        entry = NameEntry(source_text=source, status='candidate', locked=False, confidence=0, source_kind='furigana')
        if votes:
            entry.reading, entry.confidence = votes[0][0], min(1.0, votes[0][2])
            entry.conflicts = [vote[0] for vote in votes] if len(votes) > 1 else []
            if len(votes) == 1 or votes[0][1] > votes[1][1] + .01:
                entry.target_text = kana_to_hangul(entry.reading)
        return entry

    def learn(self, context, work_id, regions, page):
        """Remember the names on a page and return the work they belong to.

        A page without a known work starts one by itself, but only once it
        really shows a name, so that ordinary pages leave no trace.
        """
        def named(region):
            # The ruby tells the given name apart from the family name before it.
            read = {hint.base_text for hint in region.reading_hints}
            return [name for name, _, _ in find_names(region.source_text)
                    if name in read or not any(name.endswith(part) for part in read)]

        seen = [(f'{page}:{index}', region, named(region)) for index, region in enumerate(regions)]
        seen = [entry for entry in seen if entry[2] or entry[1].reading_hints]
        with self.db() as db:
            work = self._get(db, work_id) if work_id else self._resolve(db, context)
            key = automatic_key(context)
            if work:
                self._mark_used(db, work['id'])
            if not seen or not (work or key):
                return work
            if work is None:
                title = context.title.strip() or urlsplit(key).hostname or key
                work = {'id': self._create(db, title, automatic=True)}
                db.execute('INSERT INTO bindings VALUES (?,?)', (key, work['id']))
                self._mark_used(db, work['id'])
                self._forget_old_automatic(db)
            for place, region, names in seen:
                self._note(db, work['id'], place, region.reading_hints, names, region.source_text)
            return self._get(db, work['id'])

    @staticmethod
    def _mark_used(db, work_id):
        db.execute('UPDATE works SET used_at=? WHERE id=?', (time.time(), work_id))

    @staticmethod
    def _forget_old_automatic(db):
        """Drop the oldest works nobody ever touched."""
        db.execute('''DELETE FROM works WHERE automatic AND rowid NOT IN (SELECT rowid FROM works WHERE automatic ORDER BY rowid DESC LIMIT ?)
            AND NOT EXISTS (SELECT 1 FROM bindings WHERE work_id=works.id AND key LIKE 'title:%')
            AND NOT EXISTS (SELECT 1 FROM names WHERE work_id=works.id AND json_extract(payload, '$.status')<>'candidate')''', (AUTOMATIC_WORKS,))

    def candidates(self, context, language=KOREAN):
        """Names waiting for the user's choice on this page, most frequent first."""
        with self.db() as db:
            work = self._resolve(db, context)
            return work and self._described(db, work, {'candidate'}, language)

    def names(self, work_id, language=KOREAN):
        """Every name of a work as the window shows it, most frequent first."""
        with self.db() as db:
            return self._described(db, self._get(db, work_id), STRENGTH, language)

    @staticmethod
    def _options(entry, language):
        """Spellings to choose from. Nothing but Korean is ever used without that choice."""
        readings = entry['conflicts'] or [entry['reading'] or entry['source_text']]
        if language == KOREAN:
            return [spelling for reading in readings for spelling in spellings(reading)] + entry.get('suggestions', [])
        if language == 'en':
            return [spelling for reading in readings for spelling in romaji(reading)]
        return [entry['source_text']] if language in ('zh', 'zh-TW') and is_kanji(entry['source_text']) else []

    def _described(self, db, work, statuses, language):
        seen = {row['source']: row for row in db.execute(
            'SELECT source, COUNT(DISTINCT place) AS count, MAX(sentence) AS sentence FROM sightings WHERE work_id=? GROUP BY source', (work['id'],))}
        names = []
        entries = self._in_language(db, work, language)
        del work['entries']
        for entry in entries:
            if entry['status'] not in statuses:
                continue
            options = self._options(entry, language)
            row = seen.get(entry['source_text'])
            names.append({**entry, 'options': list(dict.fromkeys(options))[:5],
                          'count': row['count'] if row else 0, 'sentence': row['sentence'] if row else ''})
        names.sort(key=lambda name: (-name['count'], name['source_text']))
        return {'work': work, 'names': names}

    def suggest(self, work_id, proposals):
        with self.db() as db:
            for source, values in proposals.items():
                row = db.execute('SELECT payload FROM names WHERE work_id=? AND source=?', (work_id, source)).fetchone()
                if row:
                    payload = {**json.loads(row[0]), 'suggestions': values}
                    db.execute('UPDATE names SET payload=? WHERE work_id=? AND source=?', (json.dumps(payload, ensure_ascii=False), work_id, source))

    def enrich(self, items, context, work_id, target, only_page=''):
        """Add the names in each text. With ``only_page``, names nobody confirmed
        count only as far as that page itself shows how they are read."""
        work = self.get(work_id) if work_id else self.resolve(context or WorkContext())
        if not work or target not in (KOREAN, *OTHER_LANGUAGES):
            return items
        if target != KOREAN:
            with self.db() as db:
                work['entries'] = self._in_language(db, work, target)
        elif only_page:
            with self.db() as db:
                work['entries'] = [
                    entry if entry['status'] != 'candidate' else self._voted(db, work['id'], entry['source_text'], only_page).model_dump()
                    for entry in work['entries']]
        spelling, unconfirmed = {}, set()
        for entry in work['entries']:
            if entry['status'] == 'rejected' or not entry['target_text']:
                continue
            spelling[entry['source_text']] = entry['target_text']
            if entry['status'] != 'confirmed':
                unconfirmed.add(entry['source_text'])
        # The same person is also written in katakana: 呉田 and クレダ.
        for entry in work['entries']:
            other = katakana(entry['reading'])
            if entry['source_text'] in spelling and len(other) > 1 and other not in spelling:
                spelling[other] = spelling[entry['source_text']]
                unconfirmed.add(other)
        called = {entry['reading']: spelling[entry['source_text']] for entry in work['entries']
                  if len(entry['reading']) > 1 and entry['source_text'] in spelling}
        enriched = []
        for item in items:
            names = {name: spelling[name] for name in sorted(names_in(item.text, spelling))}
            # へいすけ…？ is a call by name, too, but only when nothing else is said.
            calls = {name: value for name, value in called.items() if name not in names and is_called(item.text, name)}
            names |= calls
            latin = latin_names_in(item.text, spelling)
            names |= {written: spelling[name] for written, name in latin.items()}
            # In capitals, "I WILL" and a man called Will look the same.
            calls |= {written: '' for written, name in latin.items() if written != name or name in unconfirmed}
            # Only the names inside a sentence affect it. Learning another
            # name must not discard the translations of a whole work.
            digest = hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest()
            enriched.append(item.model_copy(update={
                'glossary': names, 'unconfirmed_names': [name for name in names if name in unconfirmed or name in calls],
                'glossary_scope': f"{work['id']}:names-v2:{digest}" if names else '',
            }))
        return enriched

    def export(self, work_id=None):
        works = [self.get(work_id)] if work_id else [self.get(w['id']) for w in self.list()]
        others: dict[str, dict[str, dict[str, str]]] = {}
        with self.db() as db:
            for row in db.execute('SELECT * FROM spellings ORDER BY language, source'):
                others.setdefault(row['work_id'], {}).setdefault(row['language'], {})[row['source']] = row['text']
        # Addresses would tell whoever gets the file what was read where.
        return {'format': 1, 'works': [{'title': work['title'], 'target_language': KOREAN, 'entries': work['entries'],
                                        **({'spellings': others[work['id']]} if work['id'] in others else {})} for work in works]}

    @staticmethod
    def _imported_spellings(languages, known):
        if not isinstance(languages, dict) or not all(isinstance(texts, dict) for texts in languages.values()):
            raise ValueError('지원하지 않는 사전 파일입니다.')
        found = []
        for language in set(languages) & set(OTHER_LANGUAGES):
            for source, text in languages[language].items():
                if source in known:
                    entry = NameEntry(source_text=source, target_text=text, status='confirmed' if text else 'rejected')
                    found.append((source, language, entry.target_text))
        return found

    def import_data(self, payload):
        # Validate everything before writing. Imports get fresh identities and
        # no URL bindings, so importing cannot silently replace a live work.
        if payload.get('format') != 1 or not isinstance(payload.get('works'), list) or len(payload['works']) > 100:
            raise ValueError('지원하지 않는 사전 파일입니다.')
        validated = []
        for work in payload['works']:
            title = str(work.get('title', '')).strip()
            if not title or len(title) > 300 or len(work.get('entries', [])) > 5000:
                raise ValueError('작품명 또는 항목 수가 올바르지 않습니다.')
            entries = [NameEntry.model_validate(e) for e in work.get('entries', [])]
            validated.append((title, entries, self._imported_spellings(work.get('spellings') or {}, {entry.source_text for entry in entries})))
        ids = []
        with self.db() as db:
            for title, entries, others in validated:
                wid = 'work-' + uuid.uuid4().hex
                db.execute('INSERT INTO works(id,title,revision) VALUES (?,?,1)', (wid, title))
                for entry in entries:
                    db.execute('INSERT INTO names VALUES (?,?,?)', (wid, entry.source_text, json.dumps(entry.model_dump(), ensure_ascii=False)))
                    for reading in set(entry.conflicts + ([entry.reading] if entry.reading else [])):
                        db.execute('INSERT OR IGNORE INTO sightings VALUES (?,?,?,?,?,?)', (wid, entry.source_text, 'imported', reading, .6, ''))
                db.executemany('INSERT INTO spellings VALUES (?,?,?,?)', [(wid, *other) for other in others])
                ids.append(wid)
        nothing = {table: [] for table in TABLES}
        with self.db() as db:
            self._before = {'ids': tuple(ids), 'rows': nothing, 'different': [tuple(row) for row in db.execute('SELECT key FROM different_works')]}
        return {'imported': ids}

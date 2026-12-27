from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path


class SQLiteCache:
    def __init__(self, path: Path):
        self.path = path
        self._lock = asyncio.Lock()
        self.image_limit_bytes = 128 * 1024 * 1024
        self.image_generation = 0

    async def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(self._initialize_sync)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_sync(self) -> None:
        with closing(self._connect()) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS translation_cache (
                    cache_key TEXT PRIMARY KEY, provider TEXT NOT NULL, value TEXT NOT NULL, created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ocr_cache (
                    cache_key TEXT PRIMARY KEY, value TEXT NOT NULL, created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS image_cache (
                    cache_key TEXT PRIMARY KEY, value TEXT NOT NULL, size INTEGER NOT NULL, used_at REAL NOT NULL
                );
            """)

    @staticmethod
    def translation_key(provider: str, model: str, source: str, target: str, text: str, prompt_version: str) -> str:
        raw = json.dumps([provider, model, source, target, text, prompt_version], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    @staticmethod
    def ocr_key(image_hash: str, model: str, language: str, preprocessing: dict) -> str:
        raw = json.dumps([image_hash, model, language, preprocessing], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    async def get_translation(self, key: str) -> str | None:
        async with self._lock:
            return await asyncio.to_thread(self._get_value, "translation_cache", key)

    async def put_translation(self, key: str, provider: str, value: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._put_translation, key, provider, value)

    async def get_translations(self, keys: list[str]) -> dict[str, str]:
        if not keys:
            return {}
        async with self._lock:
            return await asyncio.to_thread(self._get_translations, keys)

    async def put_translations(self, values: list[tuple[str, str, str]]) -> None:
        if not values:
            return
        async with self._lock:
            await asyncio.to_thread(self._put_translations, values)

    async def get_ocr(self, key: str) -> str | None:
        async with self._lock:
            return await asyncio.to_thread(self._get_value, "ocr_cache", key)

    async def put_ocr(self, key: str, value: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._put_ocr, key, value)

    def _get_value(self, table: str, key: str) -> str | None:
        with closing(self._connect()) as db:
            row = db.execute(f"SELECT value FROM {table} WHERE cache_key = ?", (key,)).fetchone()
            return str(row["value"]) if row else None

    def _put_translation(self, key: str, provider: str, value: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO translation_cache VALUES (?, ?, ?, ?)", (key, provider, value, time.time()))

    def _get_translations(self, keys: list[str]) -> dict[str, str]:
        output: dict[str, str] = {}
        unique_keys = list(dict.fromkeys(keys))
        with closing(self._connect()) as db:
            # Stay below SQLite builds that retain the traditional 999 bound
            # parameter limit while still using one connection per page.
            for offset in range(0, len(unique_keys), 900):
                chunk = unique_keys[offset : offset + 900]
                placeholders = ",".join("?" for _ in chunk)
                rows = db.execute(
                    f"SELECT cache_key, value FROM translation_cache WHERE cache_key IN ({placeholders})",
                    chunk,
                ).fetchall()
                output.update({str(row["cache_key"]): str(row["value"]) for row in rows})
        return output

    def _put_translations(self, values: list[tuple[str, str, str]]) -> None:
        created_at = time.time()
        with closing(self._connect()) as db, db:
            db.executemany(
                "INSERT OR REPLACE INTO translation_cache VALUES (?, ?, ?, ?)",
                [(key, provider, value, created_at) for key, provider, value in values],
            )

    def _put_ocr(self, key: str, value: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO ocr_cache VALUES (?, ?, ?)", (key, value, time.time()))

    async def clear(self) -> None:
        async with self._lock:
            self.image_generation += 1
            await asyncio.to_thread(self._clear_sync)

    async def get_image(self, key: str) -> str | None:
        async with self._lock:
            return await asyncio.to_thread(self._get_image, key)

    def _get_image(self, key):
        with closing(self._connect()) as db, db:
            row = db.execute('SELECT value FROM image_cache WHERE cache_key=?', (key,)).fetchone()
            if row:
                db.execute('UPDATE image_cache SET used_at=? WHERE cache_key=?', (time.time(), key))
                return str(row['value'])
        return None

    async def put_image(self, key: str, value: str, generation: int | None = None) -> None:
        size = len(value.encode('utf-8'))
        if size > min(8 * 1024 * 1024, self.image_limit_bytes):
            return
        async with self._lock:
            if generation is not None and generation != self.image_generation:
                return
            await asyncio.to_thread(self._put_image, key, value, size)

    def _put_image(self, key, value, size):
        with closing(self._connect()) as db, db:
            db.execute('INSERT OR REPLACE INTO image_cache VALUES (?,?,?,?)', (key, value, size, time.time()))
            total = db.execute('SELECT COALESCE(SUM(size),0) FROM image_cache').fetchone()[0]
            for row in db.execute('SELECT cache_key,size FROM image_cache ORDER BY used_at').fetchall():
                if total <= self.image_limit_bytes:
                    break
                db.execute('DELETE FROM image_cache WHERE cache_key=?', (row['cache_key'],))
                total -= row['size']

    def _clear_sync(self) -> None:
        with closing(self._connect()) as db:
            with db:
                db.execute("DELETE FROM translation_cache")
                db.execute("DELETE FROM ocr_cache")
                db.execute("DELETE FROM image_cache")
            db.execute("VACUUM")  # Otherwise the file keeps its size.

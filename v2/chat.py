"""Persistent per-library conversations."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


class ChatStore:
    def __init__(self, library_path):
        self.path = Path(str(library_path) + ".chat.sqlite3")
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS threads(
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, created TEXT
                    NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS replies(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL
                );
            """)

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            yield db

    def list(self):
        with self.connection() as db:
            return db.execute("SELECT id,title FROM threads ORDER BY created DESC, rowid DESC").fetchall()

    def create(self):
        identity = uuid4().hex
        with self.connection() as db:
            db.execute("INSERT INTO threads(id,title) VALUES (?,?)", (identity, "新对话"))
        return identity

    def history(self, identity):
        with self.connection() as db:
            rows = db.execute("SELECT payload FROM replies WHERE thread_id=? ORDER BY id", (identity,))
            return [json.loads(row[0]) for row in rows]

    def append(self, identity, result):
        with self.connection() as db:
            db.execute("INSERT INTO replies(thread_id,payload) VALUES (?,?)",
                       (identity, json.dumps(result, ensure_ascii=False)))
            db.execute("UPDATE threads SET title=? WHERE id=? AND title='新对话'",
                       (result["question"][:36], identity))

    def delete(self, identity):
        with self.connection() as db:
            db.execute("DELETE FROM threads WHERE id=?", (identity,))

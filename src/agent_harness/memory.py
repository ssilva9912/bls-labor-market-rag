"""Conversations and long-term memory, stored locally in SQLite.

Conversations keep every turn, so a follow-up ("what about Oregon?") can be resolved from the
earlier ones. Long-term memories are short facts the user asked the agent to keep ("remember
that I benchmark wages for Seattle"); they apply to every conversation, are shown in the
interface, and can be deleted. Nothing is remembered without the user saying so.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, result TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, conversation_id TEXT, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
"""

REMEMBER = re.compile(r'^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+that)?\s*[:,]?\s+(?P<fact>.+?)\s*$',
                      re.I | re.S)
FORGET = re.compile(r'^\s*(?:please\s+)?forget(?:\s+that)?\s*[:,]?\s+(?P<fact>.+?)\s*$', re.I | re.S)
ABOUT_MEMORY = re.compile(r'\bwhat (?:do|did) you (?:remember|know) about me\b|\bwhat have i (?:asked|told) you\b'
                          r'|\b(?:list|show) (?:my|your) memor(?:y|ies)\b|\bwhat do you remember\b', re.I)


def memory_command(text: str) -> tuple[str, str] | None:
    """('remember', fact), ('forget', fact), ('recall', '') or None for an ordinary question."""
    if ABOUT_MEMORY.search(text):
        return 'recall', ''
    for kind, pattern in (('remember', REMEMBER), ('forget', FORGET)):
        match = pattern.match(text)
        if match:
            return kind, match.group('fact').rstrip('.').strip()
    return None


class MemoryStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        with self.lock:
            db = sqlite3.connect(self.path)
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys = ON')
            try:
                yield db
                db.commit()
            finally:
                db.close()

    # ---- conversations ----
    def create_conversation(self, title: str = 'New conversation') -> dict:
        now = time.time()
        conversation = {'id': uuid.uuid4().hex[:12], 'title': title[:80], 'created': now, 'updated': now}
        with self.connect() as db:
            db.execute('INSERT INTO conversations VALUES (:id, :title, :created, :updated)', conversation)
        return conversation

    def conversations(self) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                'SELECT c.*, (SELECT count(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = "user") '
                'AS turns FROM conversations c ORDER BY updated DESC')]

    def conversation(self, conversation_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute('SELECT * FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
            if row is None:
                return None
            messages = [dict(m) for m in db.execute(
                'SELECT id, role, content, result, created FROM messages WHERE conversation_id = ? ORDER BY id',
                (conversation_id,))]
        for m in messages:
            m['result'] = json.loads(m['result']) if m['result'] else None
        return {**dict(row), 'messages': messages}

    def rename(self, conversation_id: str, title: str) -> None:
        with self.connect() as db:
            db.execute('UPDATE conversations SET title = ? WHERE id = ?', (title.strip()[:80] or 'Untitled',
                                                                           conversation_id))

    def delete_conversation(self, conversation_id: str) -> None:
        with self.connect() as db:
            db.execute('DELETE FROM conversations WHERE id = ?', (conversation_id,))

    def add_message(self, conversation_id: str, role: str, content: str, result: dict | None = None) -> int:
        now = time.time()
        with self.connect() as db:
            cursor = db.execute('INSERT INTO messages (conversation_id, role, content, result, created) '
                                'VALUES (?, ?, ?, ?, ?)', (conversation_id, role, content,
                                                           json.dumps(result) if result else None, now))
            db.execute('UPDATE conversations SET updated = ? WHERE id = ?', (now, conversation_id))
            return cursor.lastrowid

    def history(self, conversation_id: str, turns: int = 3, answer_chars: int = 500) -> list[dict]:
        """The last few completed question/answer pairs, oldest first, trimmed to fit a small context."""
        conversation = self.conversation(conversation_id)
        if not conversation:
            return []
        pairs, question = [], None
        for m in conversation['messages']:
            if m['role'] == 'user':
                question = m['content']
            elif m['role'] == 'assistant' and question is not None:
                result = m['result'] or {}
                pairs.append({'question': result.get('standalone_question') or question,
                              'answer': m['content'][:answer_chars]})
                question = None
        return pairs[-turns:]

    # ---- long-term memory ----
    def remember(self, text: str, conversation_id: str | None = None) -> dict:
        memory = {'text': text.strip()[:300], 'conversation_id': conversation_id, 'created': time.time()}
        with self.connect() as db:
            memory['id'] = db.execute('INSERT INTO memories (text, conversation_id, created) VALUES '
                                      '(:text, :conversation_id, :created)', memory).lastrowid
        return memory

    def memories(self) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT * FROM memories ORDER BY id')]

    def forget(self, memory_id: int) -> None:
        with self.connect() as db:
            db.execute('DELETE FROM memories WHERE id = ?', (memory_id,))

    def forget_matching(self, text: str) -> list[dict]:
        """Delete memories containing the given words; returns what was deleted."""
        words = [w for w in re.findall(r'\w+', text.lower()) if len(w) > 2]
        removed = [m for m in self.memories() if words and all(w in m['text'].lower() for w in words)]
        for m in removed:
            self.forget(m['id'])
        return removed

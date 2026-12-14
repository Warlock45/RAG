
import sqlite3
from pathlib import Path


class DocumentRegistry:

    VALID_STATUSES = {"processing", "completed", "failed"}

    def __init__(self, db_path="./data/document_registry.db"):
        self.db_path = str(db_path)

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(
                parents=True,
                exist_ok=True
            )

        self.initialize_database()

    def _connect(self):
        connection = sqlite3.connect(
            self.db_path,
            timeout=30
        )
        connection.row_factory = sqlite3.Row
        return connection

    def _validate_hash(self, file_hash):
        if not isinstance(file_hash, str) or not file_hash.strip():
            raise ValueError("Invalid file hash")

    def initialize_database(self):
        connection = self._connect()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    file_hash TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing'
                        CHECK(status IN ('processing', 'completed', 'failed')),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            connection.commit()

        finally:
            connection.close()

    def check_duplicate(self, file_hash):
        self._validate_hash(file_hash)

        connection = self._connect()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                SELECT 1
                FROM documents
                WHERE file_hash = ? AND status = 'completed'
            """, (file_hash,))

            return cursor.fetchone() is not None

        finally:
            connection.close()

    def register_document(self, file_hash, file_name, file_path):
        self._validate_hash(file_hash)

        if not isinstance(file_name, str) or not file_name.strip():
            raise ValueError("Invalid file name")

        if not isinstance(file_path, str) or not file_path.strip():
            raise ValueError("Invalid file path")

        connection = self._connect()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                INSERT INTO documents (
                    file_hash, file_name, file_path, status
                )
                VALUES (?, ?, ?, 'processing')

                ON CONFLICT(file_hash) DO UPDATE SET
                    file_name = excluded.file_name,
                    file_path = excluded.file_path,
                    status = 'processing',
                    created_at = CURRENT_TIMESTAMP

                WHERE documents.status = 'failed'
            """, (file_hash, file_name, file_path))

            connection.commit()

            # True means this call successfully registered or
            # claimed the file for processing.
            return cursor.rowcount == 1

        finally:
            connection.close()

    def update_status(self, file_hash, status):
        self._validate_hash(file_hash)

        if status not in self.VALID_STATUSES:
            raise ValueError("Invalid document status")

        connection = self._connect()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                UPDATE documents
                SET status = ?
                WHERE file_hash = ?
            """, (status, file_hash))

            connection.commit()

            return cursor.rowcount == 1

        finally:
            connection.close()

    def get_document(self, file_hash):
        self._validate_hash(file_hash)

        connection = self._connect()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                SELECT *
                FROM documents
                WHERE file_hash = ?
            """, (file_hash,))

            result = cursor.fetchone()

            if result is None:
                return None

            return dict(result)

        finally:
            connection.close()

    def delete_document(self, file_hash):
        self._validate_hash(file_hash)

        connection = self._connect()

        try:
            cursor = connection.cursor()

            cursor.execute("""
                DELETE FROM documents
                WHERE file_hash = ?
            """, (file_hash,))

            connection.commit()

            return cursor.rowcount == 1

        finally:
            connection.close()

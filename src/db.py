import sqlite3
from contextlib import contextmanager
from pathlib import Path
import numpy as np


DEFAULT_DB_PATH = "outputs/fingerprint_adb.sqlite"


@contextmanager
def get_connection(db_path: str = DEFAULT_DB_PATH):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS fingerprints (
                fingerprint_id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL UNIQUE,
                dataset_split TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                fingerprint_id INTEGER NOT NULL,
                split_name TEXT NOT NULL,
                block_size INTEGER NOT NULL,
                var_threshold REAL NOT NULL,
                num_orientations INTEGER NOT NULL,
                c_offset REAL NOT NULL,
                min_dist REAL NOT NULL,
                psnr REAL,
                ssim REAL,
                detected_count INTEGER NOT NULL,
                gt_count INTEGER NOT NULL,
                precision REAL,
                recall REAL,
                f1 REAL,
                endings INTEGER NOT NULL,
                bifurcations INTEGER NOT NULL,
                t_total REAL NOT NULL,
                FOREIGN KEY (fingerprint_id) REFERENCES fingerprints(fingerprint_id) ON DELETE CASCADE
            );
            """
        )

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS minutiae (
                minutiae_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                fingerprint_id INTEGER NOT NULL,
                x INTEGER NOT NULL,
                y INTEGER NOT NULL,
                m_type TEXT NOT NULL CHECK (m_type IN ('ending', 'bifurcation')),
                orientation REAL NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
                FOREIGN KEY (fingerprint_id) REFERENCES fingerprints(fingerprint_id) ON DELETE CASCADE
            );
            """
        )

        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS minutiae_rtree USING rtree(
                id,
                min_x, max_x,
                min_y, max_y
            );
            """
        )

        # B-tree indexes for lookup and filtering queries
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_fingerprints_split ON fingerprints(dataset_split);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_runs_split_fp ON runs(split_name, fingerprint_id);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_minutiae_fp_type ON minutiae(fingerprint_id, m_type);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_minutiae_run ON minutiae(run_id);"
        )


def _clean_float(val):
    if val is None:
        return None
    f = float(val)
    return None if np.isnan(f) or np.isinf(f) else f


def upsert_fingerprint(
    conn: sqlite3.Connection,
    filename: str,
    dataset_split: str,
    width: int,
    height: int,
) -> int:
    conn.execute(
        """
        INSERT INTO fingerprints (filename, dataset_split, width, height)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(filename) DO UPDATE SET
            dataset_split = excluded.dataset_split,
            width = excluded.width,
            height = excluded.height;
        """,
        (filename, dataset_split, int(width), int(height)),
    )
    row = conn.execute(
        "SELECT fingerprint_id FROM fingerprints WHERE filename = ?;",
        (filename,),
    ).fetchone()
    return int(row[0])


def insert_run_and_minutiae(
    db_path: str,
    filename: str,
    split_name: str,
    width: int,
    height: int,
    params: dict,
    row_metrics: dict,
    minutiae_list: list[dict],
) -> int:
    with get_connection(db_path) as conn:
        fp_id = upsert_fingerprint(conn, filename, split_name, width, height)

        # Replace prior run rows for this fingerprint + split so re-runs stay idempotent
        old_runs = conn.execute(
            "SELECT run_id FROM runs WHERE fingerprint_id = ? AND split_name = ?;",
            (fp_id, split_name),
        ).fetchall()
        for (old_id,) in old_runs:
            m_ids = conn.execute(
                "SELECT minutiae_id FROM minutiae WHERE run_id = ?;",
                (old_id,),
            ).fetchall()
            if m_ids:
                conn.executemany(
                    "DELETE FROM minutiae_rtree WHERE id = ?;",
                    [(int(m[0]),) for m in m_ids],
                )
            conn.execute("DELETE FROM runs WHERE run_id = ?;", (old_id,))

        cur = conn.execute(
            """
            INSERT INTO runs (
                fingerprint_id, split_name,
                block_size, var_threshold, num_orientations, c_offset, min_dist,
                psnr, ssim, detected_count, gt_count, precision, recall, f1,
                endings, bifurcations, t_total
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                fp_id,
                split_name,
                int(params["block_size"]),
                float(params["var_threshold"]),
                int(params["num_orientations"]),
                float(params["c_offset"]),
                float(params["min_dist"]),
                _clean_float(row_metrics.get("psnr")),
                _clean_float(row_metrics.get("ssim")),
                int(row_metrics.get("detected_count", 0)),
                int(row_metrics.get("gt_count", 0)),
                _clean_float(row_metrics.get("precision")),
                _clean_float(row_metrics.get("recall")),
                _clean_float(row_metrics.get("f1")),
                int(row_metrics.get("endings", 0)),
                int(row_metrics.get("bifurcations", 0)),
                float(row_metrics.get("t_total", 0.0)),
            ),
        )
        run_id = int(cur.lastrowid)

        for m in minutiae_list:
            x = int(m["x"])
            y = int(m["y"])
            m_type = m["type"]
            orient = float(m.get("orientation", 0.0))

            m_cur = conn.execute(
                """
                INSERT INTO minutiae (run_id, fingerprint_id, x, y, m_type, orientation)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (run_id, fp_id, x, y, m_type, orient),
            )
            m_id = int(m_cur.lastrowid)

            conn.execute(
                """
                INSERT INTO minutiae_rtree (id, min_x, max_x, min_y, max_y)
                VALUES (?, ?, ?, ?, ?);
                """,
                (m_id, float(x), float(x), float(y), float(y)),
            )

        return run_id


def query_minutiae_in_region(
    db_path: str,
    filename: str,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    m_type: str | None = None,
) -> list[dict]:
    with get_connection(db_path) as conn:
        sql = """
            SELECT m.minutiae_id, f.filename, m.x, m.y, m.m_type, m.orientation
            FROM minutiae m
            JOIN fingerprints f ON m.fingerprint_id = f.fingerprint_id
            JOIN minutiae_rtree r ON m.minutiae_id = r.id
            WHERE f.filename = ?
              AND r.min_x >= ? AND r.max_x <= ?
              AND r.min_y >= ? AND r.max_y <= ?
        """
        params: list = [filename, float(x0), float(x1), float(y0), float(y1)]
        if m_type in ("ending", "bifurcation"):
            sql += " AND m.m_type = ?"
            params.append(m_type)
        sql += " ORDER BY m.minutiae_id;"

        rows = conn.execute(sql, params).fetchall()
        return [
            {
                "minutiae_id": r[0],
                "filename": r[1],
                "x": r[2],
                "y": r[3],
                "type": r[4],
                "orientation": r[5],
            }
            for r in rows
        ]
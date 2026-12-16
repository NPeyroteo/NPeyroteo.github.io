-- Portable core schema (SQLite now; maps 1:1 to PostgreSQL/TimescaleDB later).
-- Every fact row carries source_id + ingested_at + (where relevant) as_of / filed_at
-- so models can be built point-in-time (no look-ahead bias).

CREATE TABLE IF NOT EXISTS source (
  source_id        TEXT PRIMARY KEY,          -- e.g. 'sec_edgar'
  name             TEXT NOT NULL,
  url              TEXT NOT NULL,
  license          TEXT NOT NULL,             -- short license label
  commercial_use   TEXT NOT NULL CHECK (commercial_use IN ('yes','restricted','no','verify')),
  redistribution   TEXT NOT NULL CHECK (redistribution IN ('yes','restricted','no','verify')),
  notes            TEXT
);

CREATE TABLE IF NOT EXISTS entity (
  entity_id    INTEGER PRIMARY KEY AUTOINCREMENT,   -- internal unique company id
  legal_name   TEXT NOT NULL,
  country      TEXT,
  sector       TEXT,
  entity_type  TEXT NOT NULL DEFAULT 'company'
               CHECK (entity_type IN ('company','fund','person','government','other')),
  created_at   TEXT NOT NULL
);

-- Many external identifiers map to one entity (CIK, LEI, ISIN, ticker...).
CREATE TABLE IF NOT EXISTS entity_identifier (
  entity_id  INTEGER NOT NULL REFERENCES entity(entity_id),
  id_type    TEXT NOT NULL CHECK (id_type IN ('cik','lei','isin','figi','ticker','companies_house')),
  id_value   TEXT NOT NULL,
  source_id  TEXT NOT NULL REFERENCES source(source_id),
  valid_from TEXT,
  valid_to   TEXT,
  PRIMARY KEY (id_type, id_value, entity_id)
);
CREATE INDEX IF NOT EXISTS ix_ident_entity ON entity_identifier(entity_id);

CREATE TABLE IF NOT EXISTS price_daily (
  entity_id  INTEGER NOT NULL REFERENCES entity(entity_id),
  date       TEXT NOT NULL,
  open REAL, high REAL, low REAL, close REAL, adj_close REAL, volume REAL,
  source_id  TEXT NOT NULL REFERENCES source(source_id),
  ingested_at TEXT NOT NULL,
  PRIMARY KEY (entity_id, date, source_id)
);

-- Normalized financial statement facts (long format, point-in-time).
CREATE TABLE IF NOT EXISTS fundamental (
  entity_id    INTEGER NOT NULL REFERENCES entity(entity_id),
  metric       TEXT NOT NULL,            -- canonical name, see normalize.py
  period_end   TEXT NOT NULL,
  period_type  TEXT NOT NULL CHECK (period_type IN ('FY','Q','instant')),
  value        REAL NOT NULL,
  unit         TEXT NOT NULL,
  filed_at     TEXT NOT NULL,            -- when it became public => point-in-time key
  form         TEXT,
  accession    TEXT,                     -- source document reference
  source_id    TEXT NOT NULL REFERENCES source(source_id),
  ingested_at  TEXT NOT NULL,
  PRIMARY KEY (entity_id, metric, period_end, period_type, filed_at, source_id)
);

CREATE TABLE IF NOT EXISTS macro_series (
  series_id   TEXT NOT NULL,
  date        TEXT NOT NULL,
  value       REAL,
  source_id   TEXT NOT NULL REFERENCES source(source_id),
  ingested_at TEXT NOT NULL,
  PRIMARY KEY (series_id, date, source_id)
);

-- Financial relationship graph: every edge needs a verifiable source.
CREATE TABLE IF NOT EXISTS relationship (
  rel_id          INTEGER PRIMARY KEY AUTOINCREMENT,
  entity_a        INTEGER NOT NULL REFERENCES entity(entity_id),
  entity_b        INTEGER NOT NULL REFERENCES entity(entity_id),
  rel_type        TEXT NOT NULL CHECK (rel_type IN
                  ('owns','subsidiary_of','supplier_of','customer_of','partner','joint_venture',
                   'lender_to','investor_in','guarantor_of')),
  exposure_usd    REAL,
  ownership_pct   REAL CHECK (ownership_pct IS NULL OR (ownership_pct >= 0 AND ownership_pct <= 100)),
  source_id       TEXT NOT NULL REFERENCES source(source_id),
  source_document TEXT NOT NULL CHECK (length(source_document) > 0),  -- URL/accession; no source => no edge
  disclosed_at    TEXT NOT NULL,
  confidence      REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
  CHECK (entity_a <> entity_b)
);
CREATE INDEX IF NOT EXISTS ix_rel_a ON relationship(entity_a);
CREATE INDEX IF NOT EXISTS ix_rel_b ON relationship(entity_b);

CREATE TABLE IF NOT EXISTS ingestion_run (
  run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
  source_id   TEXT NOT NULL REFERENCES source(source_id),
  started_at  TEXT NOT NULL,
  finished_at TEXT,
  status      TEXT NOT NULL CHECK (status IN ('running','ok','failed')),
  rows_written INTEGER DEFAULT 0,
  error       TEXT
);

CREATE TABLE IF NOT EXISTS quality_issue (
  issue_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  detected_at TEXT NOT NULL,
  check_name TEXT NOT NULL,
  severity   TEXT NOT NULL CHECK (severity IN ('info','warn','error')),
  entity_id  INTEGER,
  detail     TEXT NOT NULL
);

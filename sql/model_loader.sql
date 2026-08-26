-- ================================================================
-- model_loader.sql -- strict loader for model/uniform-f12.mgw
--
-- This fragment assumes sql/fp_parts.sql has already created `rng`.
-- It loads and validates the fixed F12 microgpt model, then exposes:
--   wt(name,r,c,v)       the nine row-major weight matrices
--   uchars(i,ch)         tokenizer bytes for tokens 0..25
--   rng(id,s)            the loaded xorshift64 state (id = 1)
--   model_config         the validated architecture and BOS token
--   load_validation      one durable row per validation check
--   load_status          one durable summary row
--
-- Run from the repository root.  The model file is read once; all
-- subsequent decoding is from the in-memory image.
-- ================================================================

-- ----------------------------------------------------------------
-- 1. Capture the model in memory and expand its bytes.  Keeping a byte
-- table makes every later little-endian decode explicit and integer-only.
-- ----------------------------------------------------------------
CREATE TABLE _mgw_source(
  id    INTEGER PRIMARY KEY CHECK (id = 1),
  image BLOB
);
INSERT INTO _mgw_source(id, image)
VALUES (1, readfile('model/uniform-f12.mgw'));

CREATE TABLE _mgw_image(
  id         INTEGER PRIMARY KEY CHECK (id = 1),
  image      BLOB,
  file_bytes INTEGER NOT NULL
);
INSERT INTO _mgw_image
SELECT 1, image, coalesce(length(image), -1)
FROM _mgw_source WHERE id = 1;

CREATE TABLE _mgw_byte(
  off INTEGER PRIMARY KEY,
  v   INTEGER NOT NULL CHECK (v BETWEEN 0 AND 255)
) WITHOUT ROWID;
INSERT INTO _mgw_byte(off, v)
WITH RECURSIVE offsets(off) AS (
  SELECT 0 FROM _mgw_image WHERE file_bytes > 0
  UNION ALL
  SELECT off + 1 FROM offsets
  WHERE off + 1 < (SELECT file_bytes FROM _mgw_image WHERE id = 1)
)
SELECT off,
       16 * (instr('0123456789ABCDEF',
                   substr(hex(substr(image, off + 1, 1)), 1, 1)) - 1)
       + (instr('0123456789ABCDEF',
                substr(hex(substr(image, off + 1, 1)), 2, 1)) - 1)
FROM offsets CROSS JOIN _mgw_image;

-- ----------------------------------------------------------------
-- 2. Expected index contract for this exact inference architecture.
-- Data offsets are absolute and contiguous; every payload word is int64 LE.
-- ----------------------------------------------------------------
CREATE TABLE _mgw_expected(
  t            INTEGER PRIMARY KEY,
  name         TEXT NOT NULL UNIQUE,
  num_elements INTEGER NOT NULL,
  data_offset  INTEGER NOT NULL,
  ndims        INTEGER NOT NULL,
  rows_n       INTEGER NOT NULL,
  cols_n       INTEGER NOT NULL
);
INSERT INTO _mgw_expected VALUES
  ( 0, 'wte',                     864,   1184, 2,  27,  32),
  ( 1, 'wpe',                     256,   8096, 2,   8,  32),
  ( 2, 'lm_head',                 864,  10144, 2,  27,  32),
  ( 3, 'layers.0.attn_wq',       1024,  17056, 2,  32,  32),
  ( 4, 'layers.0.attn_wk',       1024,  25248, 2,  32,  32),
  ( 5, 'layers.0.attn_wv',       1024,  33440, 2,  32,  32),
  ( 6, 'layers.0.attn_wo',       1024,  41632, 2,  32,  32),
  ( 7, 'layers.0.mlp_fc1',       4096,  49824, 2, 128,  32),
  ( 8, 'layers.0.mlp_fc2',       4096,  82592, 2,  32, 128),
  ( 9, 'tokenizer.uchars',         26, 115360, 1,  26,   0),
  (10, 'rng.state',                 1, 115568, 1,   1,   0);

-- Decode only the u32 and int64 words used by the header/config/index.
CREATE TABLE _mgw_u32(
  off INTEGER PRIMARY KEY,
  v   INTEGER NOT NULL
) WITHOUT ROWID;
INSERT INTO _mgw_u32(off, v)
WITH
delta(d) AS (VALUES (80), (84), (88), (92)),
wanted(off) AS (
  VALUES (4), (8), (12),
         (64), (68), (72), (76), (80), (84), (88), (92)
  UNION ALL
  SELECT 128 + 96 * t + d FROM _mgw_expected CROSS JOIN delta
)
SELECT w.off,
       b0.v + (b1.v << 8) + (b2.v << 16) + (b3.v << 24)
FROM wanted w
JOIN _mgw_byte b0 ON b0.off = w.off
JOIN _mgw_byte b1 ON b1.off = w.off + 1
JOIN _mgw_byte b2 ON b2.off = w.off + 2
JOIN _mgw_byte b3 ON b3.off = w.off + 3;

CREATE TABLE _mgw_i64_meta(
  off INTEGER PRIMARY KEY,
  v   INTEGER NOT NULL
) WITHOUT ROWID;
INSERT INTO _mgw_i64_meta(off, v)
WITH
delta(d) AS (VALUES (64), (72)),
wanted(off) AS (
  VALUES (16), (24)
  UNION ALL
  SELECT 128 + 96 * t + d FROM _mgw_expected CROSS JOIN delta
)
SELECT w.off,
       (b0.v + (b1.v << 8) + (b2.v << 16) + (b3.v << 24)
        + (b4.v << 32) + (b5.v << 40) + (b6.v << 48)
        + ((b7.v & 127) << 56))
       | (CASE WHEN b7.v >= 128 THEN (1 << 63) ELSE 0 END)
FROM wanted w
JOIN _mgw_byte b0 ON b0.off = w.off
JOIN _mgw_byte b1 ON b1.off = w.off + 1
JOIN _mgw_byte b2 ON b2.off = w.off + 2
JOIN _mgw_byte b3 ON b3.off = w.off + 3
JOIN _mgw_byte b4 ON b4.off = w.off + 4
JOIN _mgw_byte b5 ON b5.off = w.off + 5
JOIN _mgw_byte b6 ON b6.off = w.off + 6
JOIN _mgw_byte b7 ON b7.off = w.off + 7;

CREATE TABLE _mgw_header(
  file_bytes   INTEGER,
  magic_hex    TEXT,
  version      INTEGER,
  endian_tag   INTEGER,
  num_tensors  INTEGER,
  index_offset INTEGER,
  data_offset  INTEGER
);
INSERT INTO _mgw_header
SELECT file_bytes, hex(substr(image, 1, 4)),
       (SELECT v FROM _mgw_u32 WHERE off = 4),
       (SELECT v FROM _mgw_u32 WHERE off = 8),
       (SELECT v FROM _mgw_u32 WHERE off = 12),
       (SELECT v FROM _mgw_i64_meta WHERE off = 16),
       (SELECT v FROM _mgw_i64_meta WHERE off = 24)
FROM _mgw_image WHERE id = 1;

CREATE TABLE _mgw_config(
  hidden_dim       INTEGER,
  num_heads        INTEGER,
  num_kv_heads     INTEGER,
  head_dim         INTEGER,
  num_layers       INTEGER,
  intermediate_dim INTEGER,
  vocab_size       INTEGER,
  max_seq_len      INTEGER
);
INSERT INTO _mgw_config
SELECT (SELECT v FROM _mgw_u32 WHERE off = 64),
       (SELECT v FROM _mgw_u32 WHERE off = 68),
       (SELECT v FROM _mgw_u32 WHERE off = 72),
       (SELECT v FROM _mgw_u32 WHERE off = 76),
       (SELECT v FROM _mgw_u32 WHERE off = 80),
       (SELECT v FROM _mgw_u32 WHERE off = 84),
       (SELECT v FROM _mgw_u32 WHERE off = 88),
       (SELECT v FROM _mgw_u32 WHERE off = 92);

-- Reconstruct each NUL-terminated ASCII index name in index order.
CREATE TABLE _mgw_name(
  t            INTEGER PRIMARY KEY,
  name         TEXT,
  first_nul    INTEGER,
  padding_zero INTEGER NOT NULL
);
INSERT INTO _mgw_name(t, name, first_nul, padding_zero)
WITH
name_bytes AS (
  SELECT e.t, b.off - (128 + 96 * e.t) AS j, b.v
  FROM _mgw_expected e
  LEFT JOIN _mgw_byte b
    ON b.off BETWEEN 128 + 96 * e.t AND 128 + 96 * e.t + 63
),
tagged AS (
  SELECT t, j, v,
         min(CASE WHEN v = 0 THEN j END) OVER (PARTITION BY t) AS z
  FROM name_bytes
)
SELECT t,
       group_concat(char(v), '' ORDER BY j)
         FILTER (WHERE z IS NOT NULL AND j < z),
       min(z),
       CASE WHEN min(z) IS NOT NULL
                  AND sum(CASE WHEN j >= z AND v <> 0 THEN 1 ELSE 0 END) = 0
            THEN 1 ELSE 0 END
FROM tagged
GROUP BY t;

CREATE TABLE _mgw_index(
  t            INTEGER PRIMARY KEY,
  name         TEXT,
  first_nul    INTEGER,
  padding_zero INTEGER,
  num_elements INTEGER,
  data_offset  INTEGER,
  ndims        INTEGER,
  rows_n       INTEGER,
  cols_n       INTEGER,
  reserved     INTEGER
);
INSERT INTO _mgw_index
SELECT e.t, n.name, n.first_nul, n.padding_zero,
       ne.v, doff.v, nd.v, r.v, c.v, z.v
FROM _mgw_expected e
LEFT JOIN _mgw_name n ON n.t = e.t
LEFT JOIN _mgw_i64_meta ne
  ON ne.off = 128 + 96 * e.t + 64
LEFT JOIN _mgw_i64_meta doff
  ON doff.off = 128 + 96 * e.t + 72
LEFT JOIN _mgw_u32 nd
  ON nd.off = 128 + 96 * e.t + 80
LEFT JOIN _mgw_u32 r
  ON r.off = 128 + 96 * e.t + 84
LEFT JOIN _mgw_u32 c
  ON c.off = 128 + 96 * e.t + 88
LEFT JOIN _mgw_u32 z
  ON z.off = 128 + 96 * e.t + 92;

-- ----------------------------------------------------------------
-- 3. Durable structural validation.  Payload decoding is gated on every
-- row below passing, so malformed metadata cannot route arbitrary bytes.
-- ----------------------------------------------------------------
CREATE TABLE load_validation(
  check_name TEXT PRIMARY KEY,
  ok         INTEGER NOT NULL CHECK (ok IN (0, 1)),
  detail     TEXT NOT NULL
) WITHOUT ROWID;

INSERT INTO load_validation VALUES
  ('source.present',
   coalesce((SELECT file_bytes >= 0 FROM _mgw_header), 0),
   'file_bytes=' || coalesce((SELECT file_bytes FROM _mgw_header), 'NULL')),
  ('header.magic',
   coalesce((SELECT magic_hex = '4D475700' FROM _mgw_header), 0),
   'expected=4D475700 got=' || coalesce((SELECT magic_hex FROM _mgw_header), 'NULL')),
  ('header.version',
   coalesce((SELECT version = 1 FROM _mgw_header), 0),
   'expected=1 got=' || coalesce((SELECT version FROM _mgw_header), 'NULL')),
  ('header.endian_tag',
   coalesce((SELECT endian_tag = 16909060 FROM _mgw_header), 0),
   'expected=16909060 got=' || coalesce((SELECT endian_tag FROM _mgw_header), 'NULL')),
  ('header.num_tensors',
   coalesce((SELECT num_tensors = 11 FROM _mgw_header), 0),
   'expected=11 got=' || coalesce((SELECT num_tensors FROM _mgw_header), 'NULL')),
  ('header.index_offset',
   coalesce((SELECT index_offset = 128 FROM _mgw_header), 0),
   'expected=128 got=' || coalesce((SELECT index_offset FROM _mgw_header), 'NULL')),
  ('header.data_offset',
   coalesce((SELECT data_offset = 1184 FROM _mgw_header), 0),
   'expected=1184 got=' || coalesce((SELECT data_offset FROM _mgw_header), 'NULL')),
  ('config.hidden_dim',
   coalesce((SELECT hidden_dim = 32 FROM _mgw_config), 0),
   'expected=32 got=' || coalesce((SELECT hidden_dim FROM _mgw_config), 'NULL')),
  ('config.num_heads',
   coalesce((SELECT num_heads = 4 FROM _mgw_config), 0),
   'expected=4 got=' || coalesce((SELECT num_heads FROM _mgw_config), 'NULL')),
  ('config.num_kv_heads',
   coalesce((SELECT num_kv_heads = 4 FROM _mgw_config), 0),
   'expected=4 got=' || coalesce((SELECT num_kv_heads FROM _mgw_config), 'NULL')),
  ('config.head_dim',
   coalesce((SELECT head_dim = 8 FROM _mgw_config), 0),
   'expected=8 got=' || coalesce((SELECT head_dim FROM _mgw_config), 'NULL')),
  ('config.num_layers',
   coalesce((SELECT num_layers = 1 FROM _mgw_config), 0),
   'expected=1 got=' || coalesce((SELECT num_layers FROM _mgw_config), 'NULL')),
  ('config.intermediate_dim',
   coalesce((SELECT intermediate_dim = 128 FROM _mgw_config), 0),
   'expected=128 got=' || coalesce((SELECT intermediate_dim FROM _mgw_config), 'NULL')),
  ('config.vocab_size',
   coalesce((SELECT vocab_size = 27 FROM _mgw_config), 0),
   'expected=27 got=' || coalesce((SELECT vocab_size FROM _mgw_config), 'NULL')),
  ('config.max_seq_len',
   coalesce((SELECT max_seq_len = 8 FROM _mgw_config), 0),
   'expected=8 got=' || coalesce((SELECT max_seq_len FROM _mgw_config), 'NULL')),
  ('index.names',
   coalesce((SELECT count(*) = 11
                    AND sum(CASE WHEN i.name = e.name THEN 1 ELSE 0 END) = 11
             FROM _mgw_index i JOIN _mgw_expected e USING (t)), 0),
   'expected=11 exact ordered names'),
  ('index.name_encoding',
   coalesce((SELECT count(*) = 11
                    AND sum(CASE WHEN first_nul BETWEEN 1 AND 63
                                      AND padding_zero = 1
                                 THEN 1 ELSE 0 END) = 11
             FROM _mgw_index), 0),
   'expected=NUL-terminated ASCII names with zero padding'),
  ('index.num_elements',
   coalesce((SELECT count(*) = 11
                    AND sum(CASE WHEN i.num_elements = e.num_elements
                                 THEN 1 ELSE 0 END) = 11
             FROM _mgw_index i JOIN _mgw_expected e USING (t)), 0),
   'expected=all 11 tensor element counts'),
  ('index.data_offsets',
   coalesce((SELECT count(*) = 11
                    AND sum(CASE WHEN i.data_offset = e.data_offset
                                 THEN 1 ELSE 0 END) = 11
             FROM _mgw_index i JOIN _mgw_expected e USING (t)), 0),
   'expected=contiguous absolute payload offsets'),
  ('index.dimensions',
   coalesce((SELECT count(*) = 11
                    AND sum(CASE WHEN i.ndims = e.ndims
                                      AND i.rows_n = e.rows_n
                                      AND i.cols_n = e.cols_n
                                 THEN 1 ELSE 0 END) = 11
             FROM _mgw_index i JOIN _mgw_expected e USING (t)), 0),
   'expected=all ndims and shape[2] values'),
  ('index.reserved',
   coalesce((SELECT count(*) = 11
                    AND sum(CASE WHEN reserved = 0 THEN 1 ELSE 0 END) = 11
             FROM _mgw_index), 0),
   'expected=all 11 reserved fields zero'),
  ('layout.file_size',
   coalesce((SELECT file_bytes = 115576 FROM _mgw_header), 0),
   'expected=115576 got=' || coalesce((SELECT file_bytes FROM _mgw_header), 'NULL'));

-- ----------------------------------------------------------------
-- 4. Decode all 14,299 payload words only after structural validation.
-- The low 63 bits are composed without overflow; OR sets bit 63 exactly.
-- ----------------------------------------------------------------
CREATE TABLE _mgw_value(
  t    INTEGER NOT NULL,
  flat INTEGER NOT NULL,
  v    INTEGER NOT NULL,
  PRIMARY KEY (t, flat)
) WITHOUT ROWID;
INSERT INTO _mgw_value(t, flat, v)
WITH RECURSIVE nums(n) AS (
  VALUES (0)
  UNION ALL
  SELECT n + 1 FROM nums WHERE n < 4095
)
SELECT i.t, nums.n,
       (b0.v + (b1.v << 8) + (b2.v << 16) + (b3.v << 24)
        + (b4.v << 32) + (b5.v << 40) + (b6.v << 48)
        + ((b7.v & 127) << 56))
       | (CASE WHEN b7.v >= 128 THEN (1 << 63) ELSE 0 END)
FROM _mgw_index i
JOIN nums ON nums.n < i.num_elements
JOIN _mgw_byte b0 ON b0.off = i.data_offset + nums.n * 8
JOIN _mgw_byte b1 ON b1.off = i.data_offset + nums.n * 8 + 1
JOIN _mgw_byte b2 ON b2.off = i.data_offset + nums.n * 8 + 2
JOIN _mgw_byte b3 ON b3.off = i.data_offset + nums.n * 8 + 3
JOIN _mgw_byte b4 ON b4.off = i.data_offset + nums.n * 8 + 4
JOIN _mgw_byte b5 ON b5.off = i.data_offset + nums.n * 8 + 5
JOIN _mgw_byte b6 ON b6.off = i.data_offset + nums.n * 8 + 6
JOIN _mgw_byte b7 ON b7.off = i.data_offset + nums.n * 8 + 7
WHERE (SELECT min(ok) FROM load_validation) = 1;

CREATE TABLE wt(
  name TEXT NOT NULL,
  r    INTEGER NOT NULL,
  c    INTEGER NOT NULL,
  v    INTEGER NOT NULL,
  PRIMARY KEY (name, r, c)
) WITHOUT ROWID;
INSERT INTO wt(name, r, c, v)
SELECT i.name, v.flat / i.cols_n, v.flat % i.cols_n, v.v
FROM _mgw_value v JOIN _mgw_index i USING (t)
WHERE i.ndims = 2;

CREATE TABLE uchars(
  i  INTEGER PRIMARY KEY,
  ch INTEGER NOT NULL CHECK (ch BETWEEN 0 AND 255)
) WITHOUT ROWID;
INSERT INTO uchars(i, ch)
SELECT v.flat, v.v
FROM _mgw_value v JOIN _mgw_index i USING (t)
WHERE i.name = 'tokenizer.uchars';

INSERT OR REPLACE INTO rng(id, s)
SELECT 1, v.v
FROM _mgw_value v JOIN _mgw_index i USING (t)
WHERE i.name = 'rng.state' AND v.flat = 0;

CREATE TABLE model_config(
  id               INTEGER PRIMARY KEY CHECK (id = 1),
  hidden_dim       INTEGER NOT NULL,
  num_heads        INTEGER NOT NULL,
  num_kv_heads     INTEGER NOT NULL,
  head_dim         INTEGER NOT NULL,
  num_layers       INTEGER NOT NULL,
  intermediate_dim INTEGER NOT NULL,
  vocab_size       INTEGER NOT NULL,
  max_seq_len      INTEGER NOT NULL,
  bos              INTEGER NOT NULL
);
INSERT INTO model_config
SELECT 1, hidden_dim, num_heads, num_kv_heads, head_dim, num_layers,
       intermediate_dim, vocab_size, max_seq_len, vocab_size - 1
FROM _mgw_config
WHERE (SELECT min(ok) FROM load_validation) = 1;

-- Payload checks are recorded beside the structural checks.
INSERT INTO load_validation VALUES
  ('payload.all_words',
   coalesce((SELECT count(*) = 14299
                    AND sum(CASE WHEN typeof(v) = 'integer' THEN 1 ELSE 0 END)
                        = 14299
             FROM _mgw_value), 0),
   'expected=14299 integer words got=' || (SELECT count(*) FROM _mgw_value)),
  ('payload.weights',
   coalesce((SELECT count(*) = 14272
                    AND sum(CASE WHEN typeof(v) = 'integer' THEN 1 ELSE 0 END)
                        = 14272
             FROM wt), 0),
   'expected=14272 rows got=' || (SELECT count(*) FROM wt)),
  ('payload.uchars',
   coalesce((SELECT count(*) = 26
                    AND sum(CASE WHEN i BETWEEN 0 AND 25
                                      AND ch = i + 97
                                      AND typeof(ch) = 'integer'
                                 THEN 1 ELSE 0 END) = 26
             FROM uchars), 0),
   'expected=26 lowercase ASCII entries got=' || (SELECT count(*) FROM uchars)),
  ('payload.rng',
   coalesce((SELECT count(*) = 1
                    AND sum(CASE WHEN id = 1 AND typeof(s) = 'integer'
                                 THEN 1 ELSE 0 END) = 1
             FROM rng), 0),
   'expected=one signed-int64 RNG state got=' || (SELECT count(*) FROM rng)),
  ('payload.config',
   coalesce((SELECT count(*) = 1
                    AND sum(CASE WHEN hidden_dim = 32 AND num_heads = 4
                                      AND num_kv_heads = 4 AND head_dim = 8
                                      AND num_layers = 1
                                      AND intermediate_dim = 128
                                      AND vocab_size = 27
                                      AND max_seq_len = 8 AND bos = 26
                                 THEN 1 ELSE 0 END) = 1
             FROM model_config), 0),
   'expected=one validated config row');

CREATE TABLE load_status(
  status        TEXT NOT NULL CHECK (status IN ('PASS', 'FAIL')),
  checks        INTEGER NOT NULL,
  failed_checks INTEGER NOT NULL,
  weight_rows   INTEGER NOT NULL,
  uchar_rows    INTEGER NOT NULL,
  rng_rows      INTEGER NOT NULL
);
INSERT INTO load_status
SELECT CASE WHEN min(ok) = 1 THEN 'PASS' ELSE 'FAIL' END,
       count(*), sum(CASE WHEN ok = 0 THEN 1 ELSE 0 END),
       (SELECT count(*) FROM wt),
       (SELECT count(*) FROM uchars),
       (SELECT count(*) FROM rng)
FROM load_validation;

-- Release the 115 KiB image and parsing expansion before inference starts.
DROP TABLE _mgw_value;
DROP TABLE _mgw_index;
DROP TABLE _mgw_name;
DROP TABLE _mgw_config;
DROP TABLE _mgw_header;
DROP TABLE _mgw_i64_meta;
DROP TABLE _mgw_u32;
DROP TABLE _mgw_expected;
DROP TABLE _mgw_byte;
DROP TABLE _mgw_image;
DROP TABLE _mgw_source;

-- The final statement makes a failed load loud while preserving the durable
-- validation rows for callers that execute without the shell's bail mode.
CREATE TABLE _mgw_load_guard(
  ok INTEGER NOT NULL CHECK (ok = 1)
);
INSERT INTO _mgw_load_guard
SELECT status = 'PASS' FROM load_status;

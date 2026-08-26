-- ================================================================
-- fp_parts.sql — Q16.48 fixed-point math in pure SQLite SQL
--
-- Ports fp_math.h (int-llm) bit-for-bit:
--   fp_mul       -> table `bus` (chained STORED generated columns)
--   fp_div(1,b)  -> view `div_view` over `divjob`   (restoring division)
--   fp_safe_exp  -> view `exp_view` over `expjob`   (dyadic squaring)
--   fp_inv_sqrt  -> view `isq_view` over `isqjob`   (Newton iterations)
--   xorshift64   -> view `rngstep` over `rngjob`
--   FNV-1a 64    -> view `fnv_view` over `fnvbytes`
--
-- SQLite has no 128-bit integers, no unsigned, no XOR operator, and
-- silently converts overflowing + / * to REAL.  Every operation below
-- therefore decomposes int64s into 32-bit limbs so no intermediate
-- ever exceeds 2^62, and rebuilds exact two's-complement results with
-- the wrapping operators << >> & |  (which never leave the integer
-- domain).  XOR(x,y) is (x|y)-(x&y), exact for all int64 pairs.
--
-- Two SQLite grammar rules shape the style throughout:
--   * << >> & | share ONE precedence level (left-associative), so
--     every composite shift/mask term is fully parenthesized;
--   * a recursive CTE may reference itself only directly in the arm's
--     FROM clause, so multi-step arithmetic inside recursion arms is
--     layered through scalar subqueries in the projection instead of
--     nested FROM subqueries.
-- ================================================================

-- ----------------------------------------------------------------
-- fp_mul as a table: INSERT (a, b), read `res` = (a*b) >> 48 with the
-- 128-bit signed product and arithmetic (floor) shift, exactly like
-- fp_w_asr(fp_w_muls(a, b), 48) in fp_math.h.
--
-- Method: P = |a|*|b| as (hi, lo) 64-bit halves via four 32x32
-- partials (the portable fp_w_umul64_), then
--   floor(P / 2^48)  =  hi*2^16 + (lo >> 48 logical)
-- and for a negative product,  asr48(-P) = -floor(P/2^48) - (P%2^48 != 0).
--
-- Contract (same as the C model's): |a*b| < 2^111 and the Q16.48
-- result fits int64 — guaranteed for all model arithmetic.
-- ----------------------------------------------------------------
CREATE TABLE bus(
  stage TEXT NOT NULL,               -- which computation this row belongs to
  g     INTEGER NOT NULL,            -- output slot (e.g. matvec row)
  s     INTEGER NOT NULL DEFAULT 0,  -- summation index (e.g. matvec column)
  a     INTEGER NOT NULL,
  b     INTEGER NOT NULL,
  neg   INTEGER AS ((a < 0) <> (b < 0)) STORED,
  ua    INTEGER AS (abs(a)) STORED,
  ub    INTEGER AS (abs(b)) STORED,
  a0    INTEGER AS (ua & 4294967295) STORED,   -- low/high 32-bit limbs
  a1    INTEGER AS (ua >> 32) STORED,
  b0    INTEGER AS (ub & 4294967295) STORED,
  b1    INTEGER AS (ub >> 32) STORED,
  -- p00 = (a0*b0) mod 2^64: a0*b0 can pass 2^63, so split b0 16/16 and
  -- add the two sub-products with 32-bit limb carries (wrapping add).
  m0    INTEGER AS ((a0 * (b0 >> 16)) << 16) STORED,
  m1    INTEGER AS (a0 * (b0 & 65535)) STORED,
  plo   INTEGER AS ((m0 & 4294967295) + (m1 & 4294967295)) STORED,
  p00   INTEGER AS ((plo & 4294967295) |
          (((((m0 >> 32) & 4294967295) + ((m1 >> 32) & 4294967295)
            + (plo >> 32)) & 4294967295) << 32)) STORED,
  -- mid = a0*b1 + (p00 >> 32)  — cannot carry (fits below 2^63)
  mid   INTEGER AS ((a0 * b1) + ((p00 >> 32) & 4294967295)) STORED,
  p10   INTEGER AS (a1 * b0) STORED,
  -- mid2 = (mid + p10) mod 2^64, carry recovered by unsigned compare
  m2lo  INTEGER AS ((mid & 4294967295) + (p10 & 4294967295)) STORED,
  mid2  INTEGER AS ((m2lo & 4294967295) |
          (((((mid >> 32) & 4294967295) + ((p10 >> 32) & 4294967295)
            + (m2lo >> 32)) & 4294967295) << 32)) STORED,
  lo    INTEGER AS ((mid2 << 32) | (p00 & 4294967295)) STORED,
  hi    INTEGER AS ((a1 * b1) + ((mid2 >> 32) & 4294967295)
          + (CASE WHEN mid2 >= 0 AND mid2 < mid THEN 4294967296 ELSE 0 END)) STORED,
  qm    INTEGER AS ((hi << 16) + ((lo >> 48) & 65535)) STORED,
  res   INTEGER AS (CASE WHEN neg = 0 THEN qm
                         WHEN (lo & 281474976710655) = 0 THEN -qm
                         ELSE -qm - 1 END) STORED
);
CREATE INDEX bus_ix ON bus(stage, g);

-- ----------------------------------------------------------------
-- fp_div(FP_ONE, b) for b > 0 — the only division inference performs
-- (softmax normalizers, exp reciprocals, temperature inverse).
--
-- C computes (2^96 / b) with a restoring-division bit loop over the
-- dividend's 97 significant bits, then truncates the quotient to its
-- low 64 bits.  Same here: 97 recursive-CTE steps; quotient bits at
-- positions >= 64 are dropped (so b=1 yields 0, exactly like C).
-- The remainder update is a wrapping 64-bit add of -b in 32-bit limbs;
-- "unsigned r >= b" is (r < 0 OR r >= b) since 0 < b < 2^63.
-- ----------------------------------------------------------------
CREATE TABLE divjob(gid INTEGER PRIMARY KEY, b INTEGER NOT NULL);

CREATE VIEW div_view AS
WITH RECURSIVE dv(gid, b, nb, i, r, q) AS (
  SELECT gid, b, 0 - b, 97, 0, 0 FROM divjob
  UNION ALL
  SELECT gid, b, nb, i - 1,
         (SELECT CASE WHEN rr < 0 OR rr >= b THEN
                   (((rr & 4294967295) + (nb & 4294967295)) & 4294967295) |
                   (((((rr >> 32) & 4294967295) + ((nb >> 32) & 4294967295)
                      + (((rr & 4294967295) + (nb & 4294967295)) >> 32)) & 4294967295) << 32)
                 ELSE rr END
          FROM (SELECT ((r << 1) | (CASE WHEN i = 97 THEN 1 ELSE 0 END)) AS rr)),
         (SELECT CASE WHEN (rr < 0 OR rr >= b) AND i - 1 < 64
                      THEN q | (1 << (i - 1)) ELSE q END
          FROM (SELECT ((r << 1) | (CASE WHEN i = 97 THEN 1 ELSE 0 END)) AS rr))
  FROM dv WHERE i > 0
)
SELECT gid, q FROM dv WHERE i = 0;

-- ----------------------------------------------------------------
-- fp_safe_exp(x): clamp to +10.0, return 0 below -10.0, else
-- exp via the dyadic limit (1 + x/2^14)^(2^14): one shifted add and
-- 14 squarings through fp_mul; negative x gets 1/exp(-x) through the
-- same restoring division as div_view.
--
-- The squaring chain operates on r >= 0 only, so its inline fp_mul
-- drops the sign handling but keeps the identical limb arithmetic
-- (a square's cross partials coincide: p01 = p10 = a0*a1).
-- ----------------------------------------------------------------
CREATE TABLE expjob(gid INTEGER PRIMARY KEY, x INTEGER NOT NULL);

CREATE VIEW exp_view AS
WITH RECURSIVE
cl AS (SELECT gid, CASE WHEN x > 2814749767106560 THEN 2814749767106560
                        ELSE x END AS xc
       FROM expjob),
dy(gid, xc, i, r) AS (
  SELECT gid, xc, 0, 281474976710656 + (abs(xc) >> 14)
  FROM cl WHERE xc >= -2814749767106560
  UNION ALL
  SELECT gid, xc, i + 1,
         (SELECT (shi << 16) + ((slo >> 48) & 65535)
          FROM (SELECT (a1 * a1) + ((mid2 >> 32) & 4294967295)
                        + (CASE WHEN mid2 >= 0 AND mid2 < mid THEN 4294967296 ELSE 0 END) AS shi,
                       ((mid2 << 32) | (p00 & 4294967295)) AS slo
                FROM (SELECT a1, p00, mid,
                             (((mid & 4294967295) + (px & 4294967295)) & 4294967295) |
                             (((((mid >> 32) & 4294967295) + ((px >> 32) & 4294967295)
                                + (((mid & 4294967295) + (px & 4294967295)) >> 32))
                               & 4294967295) << 32) AS mid2
                      FROM (SELECT a1, px, p00,
                                   (px + ((p00 >> 32) & 4294967295)) AS mid
                            FROM (SELECT a1, px,
                                         (((m0 & 4294967295) + (m1 & 4294967295)) & 4294967295) |
                                         (((((m0 >> 32) & 4294967295) + ((m1 >> 32) & 4294967295)
                                            + (((m0 & 4294967295) + (m1 & 4294967295)) >> 32))
                                           & 4294967295) << 32) AS p00
                                  FROM (SELECT a1, (a0 * a1) AS px,
                                               ((a0 * (a0 >> 16)) << 16) AS m0,
                                               (a0 * (a0 & 65535)) AS m1
                                        FROM (SELECT (r & 4294967295) AS a0,
                                                     (r >> 32) AS a1)))))))
  FROM dy WHERE i < 14
),
ps AS (SELECT gid, xc, r FROM dy WHERE i = 14),
rj(gid, b, nb, i, r, q) AS (
  SELECT gid, r, 0 - r, 97, 0, 0 FROM ps WHERE xc < 0 AND r <> 0
  UNION ALL
  SELECT gid, b, nb, i - 1,
         (SELECT CASE WHEN rr < 0 OR rr >= b THEN
                   (((rr & 4294967295) + (nb & 4294967295)) & 4294967295) |
                   (((((rr >> 32) & 4294967295) + ((nb >> 32) & 4294967295)
                      + (((rr & 4294967295) + (nb & 4294967295)) >> 32)) & 4294967295) << 32)
                 ELSE rr END
          FROM (SELECT ((r << 1) | (CASE WHEN i = 97 THEN 1 ELSE 0 END)) AS rr)),
         (SELECT CASE WHEN (rr < 0 OR rr >= b) AND i - 1 < 64
                      THEN q | (1 << (i - 1)) ELSE q END
          FROM (SELECT ((r << 1) | (CASE WHEN i = 97 THEN 1 ELSE 0 END)) AS rr))
  FROM rj WHERE i > 0
),
rq AS (SELECT gid, q FROM rj WHERE i = 0)
SELECT e.gid,
       CASE WHEN c.xc < -2814749767106560 THEN 0
            WHEN c.xc >= 0 THEN p.r
            WHEN p.r = 0 THEN 0
            ELSE (SELECT q FROM rq WHERE rq.gid = e.gid) END AS e
FROM expjob e
JOIN cl c ON c.gid = e.gid
LEFT JOIN ps p ON p.gid = e.gid;

-- ----------------------------------------------------------------
-- fp_inv_sqrt(x): 1/sqrt(x) via Newton y' = y*(3 - x*y^2)/2.
--
-- Exactly fp_math.h: normalize x = xn * 2^(2k) with xn in [2^48, 2^50)
-- (msb by table scan = CLZ), start y0 at 1.0 or 0.5 by sub-octave,
-- run 8 iterations with C's y<=0 -> y=1 early exit carried as `dead`,
-- then scale by 2^-k, saturating to INT64_MAX exactly like the C
-- 128-bit shift does.  x <= 0 returns 0.
--
-- One fp_mul per recursion, three recursions per Newton iteration:
--   phase 0: t = (y * y) >> 48
--   phase 1: t = 3.0 - ((xn * t) >> 48)          (the Newton factor)
--   phase 2: y = (y * t) >> 49, then the early-exit guard
-- The multiply is the same 32-bit-limb 128-bit product as `bus` with
-- the shift (48/49) phase-selected; ma > 0 always (y > 0 invariant,
-- xn >= 2^48), mb is signed in phase 2.  y', dead', t' each embed one
-- copy of the product chain as a layered scalar subquery.
-- ----------------------------------------------------------------
CREATE TABLE isqjob(gid INTEGER PRIMARY KEY, x INTEGER NOT NULL);

CREATE VIEW isq_view AS
WITH RECURSIVE
bt(k) AS (SELECT 0 UNION ALL SELECT k + 1 FROM bt WHERE k < 62),
prep AS (SELECT gid, x,
                (SELECT max(k) FROM bt WHERE x >= (1 << k)) AS msb
         FROM isqjob WHERE x > 0),
prep2 AS (SELECT gid, x, msb, ((msb - 48) >> 1) AS k FROM prep),
prep3 AS (SELECT gid, k,
                 CASE WHEN k >= 0 THEN x >> (2 * k) ELSE x << (-2 * k) END AS xn,
                 CASE WHEN ((msb - 48) & 1) = 0 THEN 281474976710656
                      ELSE 140737488355328 END AS y0
          FROM prep2),
nt(gid, it, phase, xn, y, dead, t) AS (
  SELECT gid, 0, 0, xn, y0, 0, 0 FROM prep3
  UNION ALL
  SELECT gid,
         it + (CASE WHEN phase = 2 THEN 1 ELSE 0 END),
         (phase + 1) % 3,
         xn,
         CASE WHEN phase < 2 OR dead THEN y ELSE
           (SELECT CASE WHEN res <= 0 THEN 1 ELSE res END
            FROM (SELECT CASE WHEN neg = 0 THEN
                           (hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1))
                         WHEN (lo & ((1 << sh) - 1)) = 0 THEN
                           -((hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1)))
                         ELSE
                           -((hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1))) - 1
                         END AS res
                  FROM (SELECT neg, sh,
                               ((mid2 << 32) | (p00 & 4294967295)) AS lo,
                               p11 + ((mid2 >> 32) & 4294967295)
                                 + (CASE WHEN mid2 >= 0 AND mid2 < mid THEN 4294967296 ELSE 0 END) AS hi
                        FROM (SELECT neg, sh, p00, p11, mid,
                                     (((mid & 4294967295) + (px10 & 4294967295)) & 4294967295) |
                                     (((((mid >> 32) & 4294967295) + ((px10 >> 32) & 4294967295)
                                        + (((mid & 4294967295) + (px10 & 4294967295)) >> 32))
                                       & 4294967295) << 32) AS mid2
                              FROM (SELECT neg, sh, p00, px10, p11,
                                           (px01 + ((p00 >> 32) & 4294967295)) AS mid
                                    FROM (SELECT neg, sh, px01, px10, p11,
                                                 (((m0 & 4294967295) + (m1 & 4294967295)) & 4294967295) |
                                                 (((((m0 >> 32) & 4294967295) + ((m1 >> 32) & 4294967295)
                                                    + (((m0 & 4294967295) + (m1 & 4294967295)) >> 32))
                                                   & 4294967295) << 32) AS p00
                                          FROM (SELECT neg, sh,
                                                       ((a0 * (b0 >> 16)) << 16) AS m0,
                                                       (a0 * (b0 & 65535)) AS m1,
                                                       (a0 * b1) AS px01,
                                                       (a1 * b0) AS px10,
                                                       (a1 * b1) AS p11
                                                FROM (SELECT ((ma < 0) <> (mb < 0)) AS neg,
                                                             (abs(ma) & 4294967295) AS a0,
                                                             (abs(ma) >> 32) AS a1,
                                                             (abs(mb) & 4294967295) AS b0,
                                                             (abs(mb) >> 32) AS b1,
                                                             CASE WHEN phase = 2 THEN 49 ELSE 48 END AS sh
                                                      FROM (SELECT CASE WHEN phase = 1 THEN xn ELSE y END AS ma,
                                                                   CASE WHEN phase = 0 THEN y ELSE t END AS mb)))))))))
         END,
         CASE WHEN dead THEN 1 WHEN phase <> 2 THEN 0 ELSE
           (SELECT CASE WHEN res <= 0 THEN 1 ELSE 0 END
            FROM (SELECT CASE WHEN neg = 0 THEN
                           (hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1))
                         WHEN (lo & ((1 << sh) - 1)) = 0 THEN
                           -((hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1)))
                         ELSE
                           -((hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1))) - 1
                         END AS res
                  FROM (SELECT neg, sh,
                               ((mid2 << 32) | (p00 & 4294967295)) AS lo,
                               p11 + ((mid2 >> 32) & 4294967295)
                                 + (CASE WHEN mid2 >= 0 AND mid2 < mid THEN 4294967296 ELSE 0 END) AS hi
                        FROM (SELECT neg, sh, p00, p11, mid,
                                     (((mid & 4294967295) + (px10 & 4294967295)) & 4294967295) |
                                     (((((mid >> 32) & 4294967295) + ((px10 >> 32) & 4294967295)
                                        + (((mid & 4294967295) + (px10 & 4294967295)) >> 32))
                                       & 4294967295) << 32) AS mid2
                              FROM (SELECT neg, sh, p00, px10, p11,
                                           (px01 + ((p00 >> 32) & 4294967295)) AS mid
                                    FROM (SELECT neg, sh, px01, px10, p11,
                                                 (((m0 & 4294967295) + (m1 & 4294967295)) & 4294967295) |
                                                 (((((m0 >> 32) & 4294967295) + ((m1 >> 32) & 4294967295)
                                                    + (((m0 & 4294967295) + (m1 & 4294967295)) >> 32))
                                                   & 4294967295) << 32) AS p00
                                          FROM (SELECT neg, sh,
                                                       ((a0 * (b0 >> 16)) << 16) AS m0,
                                                       (a0 * (b0 & 65535)) AS m1,
                                                       (a0 * b1) AS px01,
                                                       (a1 * b0) AS px10,
                                                       (a1 * b1) AS p11
                                                FROM (SELECT ((ma < 0) <> (mb < 0)) AS neg,
                                                             (abs(ma) & 4294967295) AS a0,
                                                             (abs(ma) >> 32) AS a1,
                                                             (abs(mb) & 4294967295) AS b0,
                                                             (abs(mb) >> 32) AS b1,
                                                             CASE WHEN phase = 2 THEN 49 ELSE 48 END AS sh
                                                      FROM (SELECT CASE WHEN phase = 1 THEN xn ELSE y END AS ma,
                                                                   CASE WHEN phase = 0 THEN y ELSE t END AS mb)))))))))
         END,
         CASE WHEN dead THEN 0 WHEN phase = 2 THEN 0 ELSE
           (SELECT CASE WHEN phase = 0 THEN res ELSE 844424930131968 - res END
            FROM (SELECT CASE WHEN neg = 0 THEN
                           (hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1))
                         WHEN (lo & ((1 << sh) - 1)) = 0 THEN
                           -((hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1)))
                         ELSE
                           -((hi << (64 - sh)) + ((lo >> sh) & ((1 << (64 - sh)) - 1))) - 1
                         END AS res
                  FROM (SELECT neg, sh,
                               ((mid2 << 32) | (p00 & 4294967295)) AS lo,
                               p11 + ((mid2 >> 32) & 4294967295)
                                 + (CASE WHEN mid2 >= 0 AND mid2 < mid THEN 4294967296 ELSE 0 END) AS hi
                        FROM (SELECT neg, sh, p00, p11, mid,
                                     (((mid & 4294967295) + (px10 & 4294967295)) & 4294967295) |
                                     (((((mid >> 32) & 4294967295) + ((px10 >> 32) & 4294967295)
                                        + (((mid & 4294967295) + (px10 & 4294967295)) >> 32))
                                       & 4294967295) << 32) AS mid2
                              FROM (SELECT neg, sh, p00, px10, p11,
                                           (px01 + ((p00 >> 32) & 4294967295)) AS mid
                                    FROM (SELECT neg, sh, px01, px10, p11,
                                                 (((m0 & 4294967295) + (m1 & 4294967295)) & 4294967295) |
                                                 (((((m0 >> 32) & 4294967295) + ((m1 >> 32) & 4294967295)
                                                    + (((m0 & 4294967295) + (m1 & 4294967295)) >> 32))
                                                   & 4294967295) << 32) AS p00
                                          FROM (SELECT neg, sh,
                                                       ((a0 * (b0 >> 16)) << 16) AS m0,
                                                       (a0 * (b0 & 65535)) AS m1,
                                                       (a0 * b1) AS px01,
                                                       (a1 * b0) AS px10,
                                                       (a1 * b1) AS p11
                                                FROM (SELECT ((ma < 0) <> (mb < 0)) AS neg,
                                                             (abs(ma) & 4294967295) AS a0,
                                                             (abs(ma) >> 32) AS a1,
                                                             (abs(mb) & 4294967295) AS b0,
                                                             (abs(mb) >> 32) AS b1,
                                                             CASE WHEN phase = 2 THEN 49 ELSE 48 END AS sh
                                                      FROM (SELECT CASE WHEN phase = 1 THEN xn ELSE y END AS ma,
                                                                   CASE WHEN phase = 0 THEN y ELSE t END AS mb)))))))))
         END
  FROM nt WHERE it < 8
),
fin AS (SELECT gid, y FROM nt WHERE it = 8)
SELECT j.gid,
       CASE WHEN j.x <= 0 THEN 0
            WHEN p2.k >= 0 THEN
              (CASE WHEN (f.y >> p2.k) < 0 THEN 0 ELSE f.y >> p2.k END)
            WHEN f.y > (9223372036854775807 >> (0 - p2.k)) THEN 9223372036854775807
            ELSE f.y << (0 - p2.k) END AS r
FROM isqjob j
LEFT JOIN prep2 p2 ON p2.gid = j.gid
LEFT JOIN fin f ON f.gid = j.gid;

-- ----------------------------------------------------------------
-- xorshift64 PRNG — fp_rng_next():
--   s ^= s << 13;  s ^= s >> 7 (logical);  s ^= s << 17
-- State lives in `rng` (one row, two's-complement int64 bit pattern).
-- Each step below is XOR(s, t) spelled (s|t)-(s&t); the logical right
-- shift masks the sign-extension bits off the arithmetic >>.
-- Uniform draw = state >> 16 logical (top 48 bits).
-- ----------------------------------------------------------------
CREATE TABLE rng(id INTEGER PRIMARY KEY CHECK (id = 1), s INTEGER NOT NULL);

-- One xorshift64 step as a view: put the current state in rngjob, read
-- the advanced state (nx) and the uniform draw (u = nx >> 16 logical).
CREATE TABLE rngjob(gid INTEGER PRIMARY KEY, s INTEGER NOT NULL);

CREATE VIEW rngstep AS
SELECT gid, s3 AS nx, (s3 >> 16) & 281474976710655 AS u
FROM (SELECT gid, ((s2 | t3) - (s2 & t3)) AS s3
      FROM (SELECT gid, s2, (s2 << 17) AS t3
            FROM (SELECT gid, ((s1 | t2) - (s1 & t2)) AS s2
                  FROM (SELECT gid, s1, ((s1 >> 7) & 144115188075855871) AS t2
                        FROM (SELECT gid, ((s | t1) - (s & t1)) AS s1
                              FROM (SELECT gid, s, (s << 13) AS t1
                                    FROM rngjob))))));

-- ----------------------------------------------------------------
-- FNV-1a 64 over a byte sequence: h = 14695981039346656037 (as int64:
-- -3750763034362895579); per byte: h = (h XOR byte) * 1099511628211
-- mod 2^64.  The prime is 2^40 + 435, so the wrapping product is
-- (h << 40) + h*435, with h*435 built from 32-bit limbs.
-- Load bytes into fnvbytes with contiguous seq starting at 1.
-- ----------------------------------------------------------------
CREATE TABLE fnvbytes(seq INTEGER PRIMARY KEY, b INTEGER NOT NULL) WITHOUT ROWID;

CREATE VIEW fnv_view AS
WITH RECURSIVE f(n, h) AS (
  SELECT 0, -3750763034362895579
  UNION ALL
  SELECT fb.seq,
         -- h' = wadd(x<<40, wadd(xl*435, (xh*435)<<32)) in 32-bit limbs
         (SELECT (((x40 & 4294967295) + (w2 & 4294967295)) & 4294967295) |
                 (((((x40 >> 32) & 4294967295) + ((w2 >> 32) & 4294967295)
                    + (((x40 & 4294967295) + (w2 & 4294967295)) >> 32)) & 4294967295) << 32)
          FROM (SELECT x40,
                       (((t1 & 4294967295) + (t2 & 4294967295)) & 4294967295) |
                       (((((t1 >> 32) & 4294967295) + ((t2 >> 32) & 4294967295)
                          + (((t1 & 4294967295) + (t2 & 4294967295)) >> 32)) & 4294967295) << 32) AS w2
                FROM (SELECT (x << 40) AS x40,
                             ((x & 4294967295) * 435) AS t1,
                             ((((x >> 32) & 4294967295) * 435) << 32) AS t2
                      FROM (SELECT ((f.h | fb.b) - (f.h & fb.b)) AS x))))
  FROM f JOIN fnvbytes fb ON fb.seq = f.n + 1
)
SELECT n, h FROM f;

-- ================================================================
-- inference.sql -- bit-exact microgpt generation pipeline
--
-- Loader contract (created and populated before this fragment):
--   wt(name, r, c, v)  -- Q16.48 model weights
--   uchars(i, ch)      -- token id to byte value
--   rng(id, s)         -- id=1, signed xorshift64 state
--
-- The fixed-point objects from fp_parts.sql must also exist.  This file
-- deliberately contains no model values and no generated names.  It runs
-- the complete 20-sample generation, retains raw logits, hashes both
-- streams through fnv_view, and prints the project exit gate.
-- ================================================================

-- Runtime constants are derived through the same integer primitives as C.
CREATE TABLE inf_const(name TEXT PRIMARY KEY, v INTEGER NOT NULL) WITHOUT ROWID;
DELETE FROM isqjob;
INSERT INTO isqjob(gid, x) VALUES(1, 8 * 281474976710656);
INSERT INTO inf_const SELECT 'attn_scale', r FROM isq_view WHERE gid = 1;
DELETE FROM isqjob;
DELETE FROM divjob;
INSERT INTO divjob(gid, b) VALUES(1, 140737488355328);
INSERT INTO inf_const SELECT 'inv_t', q FROM div_view WHERE gid = 1;
DELETE FROM divjob;

-- Long-lived generation state and observable outputs.
CREATE TABLE inf_cur(
  id INTEGER PRIMARY KEY CHECK(id = 1),
  si INTEGER NOT NULL,
  p INTEGER NOT NULL,
  token INTEGER NOT NULL,
  active INTEGER NOT NULL
);
INSERT INTO inf_cur VALUES(1, 0, 0, 26, 1);

CREATE TABLE inf_counter(id INTEGER PRIMARY KEY CHECK(id = 1), steps INTEGER NOT NULL);
INSERT INTO inf_counter VALUES(1, 0);

CREATE TABLE inf_tick(n INTEGER PRIMARY KEY);
CREATE TABLE inf_kv(
  si INTEGER NOT NULL,
  p INTEGER NOT NULL,
  i INTEGER NOT NULL,
  kval INTEGER NOT NULL,
  vval INTEGER NOT NULL,
  PRIMARY KEY(si, p, i)
) WITHOUT ROWID;
CREATE TABLE logit_log(
  step INTEGER NOT NULL,
  t INTEGER NOT NULL,
  v INTEGER NOT NULL,
  PRIMARY KEY(step, t)
) WITHOUT ROWID;
CREATE TABLE sample_chars(
  si INTEGER NOT NULL,
  ord INTEGER NOT NULL,
  b INTEGER NOT NULL,
  PRIMARY KEY(si, ord)
) WITHOUT ROWID;
CREATE TABLE sample_log(
  step INTEGER PRIMARY KEY,
  si INTEGER NOT NULL,
  p INTEGER NOT NULL,
  in_tok INTEGER NOT NULL,
  out_tok INTEGER NOT NULL,
  total INTEGER NOT NULL,
  u INTEGER NOT NULL,
  r INTEGER NOT NULL,
  rng_after INTEGER NOT NULL
);

-- This compact trace has the same stage names and coordinates as trace.txt.
-- It is intentionally retained: it turns any future bit mismatch into a
-- direct relational diff without changing the inference path.
CREATE TABLE inf_trace(
  si INTEGER NOT NULL,
  p INTEGER NOT NULL,
  stage TEXT NOT NULL,
  i INTEGER NOT NULL,
  j INTEGER NOT NULL,
  v INTEGER NOT NULL
);
CREATE INDEX inf_trace_ix ON inf_trace(si, p, stage, i, j);

-- Per-forward scratch tables.  All arithmetic values remain INTEGER.
CREATE TABLE inf_x(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_xr(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_xn(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_q(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_k(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_v(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_ao(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_xnm(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_h1(i INTEGER PRIMARY KEY, pre INTEGER NOT NULL, v INTEGER NOT NULL);
CREATE TABLE inf_lg(t INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_pb(t INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_vec(i INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_scale(slot TEXT PRIMARY KEY, v INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE inf_exp(g INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_div(g INTEGER PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE inf_rngnext(s INTEGER NOT NULL, u INTEGER NOT NULL);
CREATE TABLE inf_att(
  h INTEGER NOT NULL,
  s INTEGER NOT NULL,
  dot INTEGER NOT NULL,
  al INTEGER NOT NULL DEFAULT 0,
  e INTEGER NOT NULL DEFAULT 0,
  w INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(h, s)
) WITHOUT ROWID;
CREATE TABLE inf_ameta(
  h INTEGER PRIMARY KEY,
  mx INTEGER NOT NULL,
  sm INTEGER NOT NULL DEFAULT 0,
  inv INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE inf_sample(
  total INTEGER NOT NULL,
  u INTEGER NOT NULL DEFAULT 0,
  r INTEGER NOT NULL DEFAULT 0,
  choice INTEGER NOT NULL DEFAULT 0
);

CREATE TRIGGER inf_run_one AFTER INSERT ON inf_tick BEGIN
  -- A tick's coordinates are fixed by n.  Position zero starts a new sample;
  -- the token/active fields otherwise carry the previous sampling decision.
  UPDATE inf_cur
     SET si = (NEW.n - 1) / 8,
         p = (NEW.n - 1) % 8,
         token = CASE WHEN (NEW.n - 1) % 8 = 0 THEN 26 ELSE token END,
         active = CASE WHEN (NEW.n - 1) % 8 = 0 THEN 1 ELSE active END
   WHERE id = 1;

  DELETE FROM bus;
  DELETE FROM divjob;
  DELETE FROM expjob;
  DELETE FROM isqjob;
  DELETE FROM rngjob;
  DELETE FROM inf_x;
  DELETE FROM inf_xr;
  DELETE FROM inf_xn;
  DELETE FROM inf_q;
  DELETE FROM inf_k;
  DELETE FROM inf_v;
  DELETE FROM inf_ao;
  DELETE FROM inf_xnm;
  DELETE FROM inf_h1;
  DELETE FROM inf_lg;
  DELETE FROM inf_pb;
  DELETE FROM inf_vec;
  DELETE FROM inf_scale;
  DELETE FROM inf_exp;
  DELETE FROM inf_div;
  DELETE FROM inf_rngnext;
  DELETE FROM inf_att;
  DELETE FROM inf_ameta;
  DELETE FROM inf_sample;

  -- Raw token + position embedding (x0pre).
  INSERT INTO inf_x(i, v)
  SELECT te.c, te.v + pe.v
    FROM wt AS te
    JOIN wt AS pe ON pe.name = 'wpe' AND pe.r = (SELECT p FROM inf_cur) AND pe.c = te.c
   WHERE te.name = 'wte'
     AND te.r = (SELECT token FROM inf_cur)
     AND (SELECT active FROM inf_cur) = 1
   ORDER BY te.c;
  INSERT INTO inf_trace
  SELECT c.si, c.p, 'x0pre', x.i, -1, x.v FROM inf_x x CROSS JOIN inf_cur c;

  -- Initial RMSNorm mutates x in the C implementation (x0).
  INSERT INTO bus(stage, g, s, a, b)
  SELECT 'r0sq', i, 0, v, v FROM inf_x ORDER BY i;
  INSERT INTO isqjob(gid, x)
  SELECT 1, SUM(res) / 32 + 2814749767 FROM bus WHERE stage = 'r0sq'
  HAVING COUNT(*) > 0;
  INSERT INTO inf_scale SELECT 'r0', r FROM isq_view WHERE gid = 1;
  DELETE FROM bus;
  INSERT INTO bus(stage, g, s, a, b)
  SELECT 'r0', i, 0, v, (SELECT v FROM inf_scale WHERE slot = 'r0')
    FROM inf_x ORDER BY i;
  UPDATE inf_x SET v = (SELECT res FROM bus WHERE stage = 'r0' AND g = inf_x.i);
  INSERT INTO inf_trace
  SELECT c.si, c.p, 'x0', x.i, -1, x.v FROM inf_x x CROSS JOIN inf_cur c;

  -- Layer residual is normalized once more before Q/K/V (xn).
  INSERT INTO inf_xr SELECT * FROM inf_x ORDER BY i;
  DELETE FROM bus;
  DELETE FROM isqjob;
  INSERT INTO bus(stage, g, s, a, b)
  SELECT 'r1sq', i, 0, v, v FROM inf_x ORDER BY i;
  INSERT INTO isqjob(gid, x)
  SELECT 1, SUM(res) / 32 + 2814749767 FROM bus WHERE stage = 'r1sq'
  HAVING COUNT(*) > 0;
  INSERT INTO inf_scale SELECT 'r1', r FROM isq_view WHERE gid = 1;
  DELETE FROM bus;
  INSERT INTO bus(stage, g, s, a, b)
  SELECT 'r1', i, 0, v, (SELECT v FROM inf_scale WHERE slot = 'r1')
    FROM inf_x ORDER BY i;
  INSERT INTO inf_xn
  SELECT g, res FROM bus WHERE stage = 'r1' ORDER BY g;
  INSERT INTO inf_trace
  SELECT c.si, c.p, 'xn', x.i, -1, x.v FROM inf_xn x CROSS JOIN inf_cur c;

  -- Three 32x32 matvecs.
  DELETE FROM bus;
  INSERT INTO bus(stage, g, s, a, b)
  SELECT CASE w.name
           WHEN 'layers.0.attn_wq' THEN 'q'
           WHEN 'layers.0.attn_wk' THEN 'k'
           ELSE 'v'
         END,
         w.r, w.c, w.v, x.v
    FROM wt w JOIN inf_xn x ON x.i = w.c
   WHERE w.name IN ('layers.0.attn_wq', 'layers.0.attn_wk', 'layers.0.attn_wv')
   ORDER BY w.name, w.r, w.c;
  INSERT INTO inf_q SELECT g, SUM(res) FROM bus WHERE stage = 'q' GROUP BY g ORDER BY g;
  INSERT INTO inf_k SELECT g, SUM(res) FROM bus WHERE stage = 'k' GROUP BY g ORDER BY g;
  INSERT INTO inf_v SELECT g, SUM(res) FROM bus WHERE stage = 'v' GROUP BY g ORDER BY g;
  INSERT INTO inf_trace SELECT c.si,c.p,'q',z.i,-1,z.v FROM inf_q z CROSS JOIN inf_cur c;
  INSERT INTO inf_trace SELECT c.si,c.p,'k',z.i,-1,z.v FROM inf_k z CROSS JOIN inf_cur c;
  INSERT INTO inf_trace SELECT c.si,c.p,'v',z.i,-1,z.v FROM inf_v z CROSS JOIN inf_cur c;
  INSERT INTO inf_kv(si, p, i, kval, vval)
  SELECT c.si, c.p, k.i, k.v, v.v
    FROM inf_k k JOIN inf_v v USING(i) CROSS JOIN inf_cur c
   ORDER BY k.i;

  -- Causal multi-head attention.
  DELETE FROM bus;
  INSERT INTO bus(stage, g, s, a, b)
  SELECT 'dot', (q.i / 8) * 8 + z.p, q.i % 8, q.v, z.kval
    FROM inf_q q
    JOIN inf_cur c
    JOIN inf_kv z ON z.si = c.si AND z.p <= c.p AND z.i = q.i
   ORDER BY q.i / 8, z.p, q.i % 8;
  INSERT INTO inf_att(h, s, dot)
  SELECT g / 8, g % 8, SUM(res) FROM bus WHERE stage = 'dot' GROUP BY g ORDER BY g;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'dot',a.h,a.s,a.dot FROM inf_att a CROSS JOIN inf_cur c;
  DELETE FROM bus;
  INSERT INTO bus(stage, g, s, a, b)
  SELECT 'al', h * 8 + s, 0, dot,
         (SELECT v FROM inf_const WHERE name = 'attn_scale')
    FROM inf_att ORDER BY h,s;
  UPDATE inf_att SET al = (SELECT res FROM bus WHERE stage='al' AND g=inf_att.h*8+inf_att.s);
  INSERT INTO inf_trace
  SELECT c.si,c.p,'al',a.h,a.s,a.al FROM inf_att a CROSS JOIN inf_cur c;
  INSERT INTO inf_ameta(h, mx)
  SELECT h, MAX(al) FROM inf_att GROUP BY h ORDER BY h;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'amx',m.h,-1,m.mx FROM inf_ameta m CROSS JOIN inf_cur c;
  DELETE FROM expjob;
  INSERT INTO expjob(gid, x)
  SELECT a.h * 8 + a.s, a.al - m.mx
    FROM inf_att a JOIN inf_ameta m USING(h) ORDER BY a.h,a.s;
  INSERT INTO inf_exp SELECT gid, e FROM exp_view ORDER BY gid;
  UPDATE inf_att SET e=(SELECT v FROM inf_exp WHERE g=inf_att.h*8+inf_att.s);
  INSERT INTO inf_trace
  SELECT c.si,c.p,'aexp',a.h,a.s,a.e FROM inf_att a CROSS JOIN inf_cur c;
  UPDATE inf_ameta SET sm = COALESCE((SELECT SUM(e) FROM inf_att WHERE h=inf_ameta.h),1);
  UPDATE inf_ameta SET sm = 1 WHERE sm = 0;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'asm',m.h,-1,m.sm FROM inf_ameta m CROSS JOIN inf_cur c;
  DELETE FROM divjob;
  INSERT INTO divjob(gid,b) SELECT h,sm FROM inf_ameta ORDER BY h;
  INSERT INTO inf_div SELECT gid,q FROM div_view ORDER BY gid;
  UPDATE inf_ameta SET inv=(SELECT v FROM inf_div WHERE g=inf_ameta.h);
  INSERT INTO inf_trace
  SELECT c.si,c.p,'ainv',m.h,-1,m.inv FROM inf_ameta m CROSS JOIN inf_cur c;
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'aw', a.h*8+a.s, 0, a.e, m.inv
    FROM inf_att a JOIN inf_ameta m USING(h) ORDER BY a.h,a.s;
  UPDATE inf_att SET w=(SELECT res FROM bus WHERE stage='aw' AND g=inf_att.h*8+inf_att.s);
  INSERT INTO inf_trace
  SELECT c.si,c.p,'aw',a.h,a.s,a.w FROM inf_att a CROSS JOIN inf_cur c;
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'ao', z.i, a.s, a.w, z.vval
    FROM inf_att a
    JOIN inf_cur c
    JOIN inf_kv z ON z.si=c.si AND z.p=a.s AND z.i/8=a.h
   ORDER BY z.i,a.s;
  INSERT INTO inf_ao SELECT g,SUM(res) FROM bus WHERE stage='ao' GROUP BY g ORDER BY g;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'ao',z.i,-1,z.v FROM inf_ao z CROSS JOIN inf_cur c;

  -- Attention output projection plus residual (xmid).
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'wo',w.r,w.c,w.v,a.v
    FROM wt w JOIN inf_ao a ON a.i=w.c
   WHERE w.name='layers.0.attn_wo'
   ORDER BY w.r,w.c;
  INSERT INTO inf_vec
  SELECT b.g,SUM(b.res)+r.v
    FROM bus b JOIN inf_xr r ON r.i=b.g
   WHERE b.stage='wo' GROUP BY b.g ORDER BY b.g;
  DELETE FROM inf_x;
  INSERT INTO inf_x SELECT * FROM inf_vec ORDER BY i;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'xmid',z.i,-1,z.v FROM inf_x z CROSS JOIN inf_cur c;

  -- MLP RMSNorm (xnm).
  DELETE FROM inf_xr;
  INSERT INTO inf_xr SELECT * FROM inf_x ORDER BY i;
  DELETE FROM bus;
  DELETE FROM isqjob;
  INSERT INTO bus(stage,g,s,a,b) SELECT 'r2sq',i,0,v,v FROM inf_x ORDER BY i;
  INSERT INTO isqjob(gid,x)
  SELECT 1,SUM(res)/32+2814749767 FROM bus WHERE stage='r2sq' HAVING COUNT(*)>0;
  INSERT INTO inf_scale SELECT 'r2',r FROM isq_view WHERE gid=1;
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'r2',i,0,v,(SELECT v FROM inf_scale WHERE slot='r2') FROM inf_x ORDER BY i;
  INSERT INTO inf_xnm SELECT g,res FROM bus WHERE stage='r2' ORDER BY g;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'xnm',z.i,-1,z.v FROM inf_xnm z CROSS JOIN inf_cur c;

  -- 32 -> 128 -> 32 MLP and residual (xout).
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'fc1',w.r,w.c,w.v,x.v
    FROM wt w JOIN inf_xnm x ON x.i=w.c
   WHERE w.name='layers.0.mlp_fc1'
   ORDER BY w.r,w.c;
  INSERT INTO inf_h1
  SELECT g,SUM(res),CASE WHEN SUM(res)>0 THEN SUM(res) ELSE 0 END
    FROM bus WHERE stage='fc1' GROUP BY g ORDER BY g;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'h1pre',z.i,-1,z.pre FROM inf_h1 z CROSS JOIN inf_cur c;
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'fc2',w.r,w.c,w.v,h.v
    FROM wt w JOIN inf_h1 h ON h.i=w.c
   WHERE w.name='layers.0.mlp_fc2'
   ORDER BY w.r,w.c;
  DELETE FROM inf_vec;
  INSERT INTO inf_vec
  SELECT b.g,SUM(b.res)+r.v
    FROM bus b JOIN inf_xr r ON r.i=b.g
   WHERE b.stage='fc2' GROUP BY b.g ORDER BY b.g;
  DELETE FROM inf_x;
  INSERT INTO inf_x SELECT * FROM inf_vec ORDER BY i;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'xout',z.i,-1,z.v FROM inf_x z CROSS JOIN inf_cur c;

  -- Raw logits are observed before temperature scaling.
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'logit',w.r,w.c,w.v,x.v
    FROM wt w JOIN inf_x x ON x.i=w.c
   WHERE w.name='lm_head'
   ORDER BY w.r,w.c;
  INSERT INTO inf_lg SELECT g,SUM(res) FROM bus WHERE stage='logit' GROUP BY g ORDER BY g;
  UPDATE inf_counter SET steps=steps+1 WHERE (SELECT active FROM inf_cur)=1;
  INSERT INTO logit_log
  SELECT n.steps,l.t,l.v FROM inf_lg l CROSS JOIN inf_counter n ORDER BY l.t;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'L',z.t,-1,z.v FROM inf_lg z CROSS JOIN inf_cur c;

  -- Temperature 0.5 and vocabulary softmax.
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'temp',t,0,v,(SELECT v FROM inf_const WHERE name='inv_t')
    FROM inf_lg ORDER BY t;
  UPDATE inf_lg SET v=(SELECT res FROM bus WHERE stage='temp' AND g=inf_lg.t);
  INSERT INTO inf_scale SELECT 'lmax',MAX(v) FROM inf_lg HAVING COUNT(*)>0;
  DELETE FROM expjob;
  DELETE FROM inf_exp;
  INSERT INTO expjob(gid,x)
  SELECT t,v-(SELECT v FROM inf_scale WHERE slot='lmax') FROM inf_lg ORDER BY t;
  INSERT INTO inf_exp SELECT gid,e FROM exp_view ORDER BY gid;
  INSERT INTO inf_scale
  SELECT 'lsm',CASE WHEN SUM(v)=0 THEN 1 ELSE SUM(v) END FROM inf_exp HAVING COUNT(*)>0;
  DELETE FROM divjob;
  DELETE FROM inf_div;
  INSERT INTO divjob(gid,b) SELECT 100,v FROM inf_scale WHERE slot='lsm';
  INSERT INTO inf_div SELECT gid,q FROM div_view;
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'prob',e.g,0,e.v,(SELECT v FROM inf_div WHERE g=100)
    FROM inf_exp e ORDER BY e.g;
  INSERT INTO inf_pb SELECT g,res FROM bus WHERE stage='prob' ORDER BY g;
  INSERT INTO inf_trace
  SELECT c.si,c.p,'P',z.t,-1,z.v FROM inf_pb z CROSS JOIN inf_cur c;

  -- weighted_choice(): no RNG draw for an all-zero distribution.
  INSERT INTO inf_sample(total)
  SELECT SUM(v) FROM inf_pb HAVING COUNT(*)>0;
  DELETE FROM rngjob;
  INSERT INTO rngjob(gid,s)
  SELECT 1,r.s FROM rng r CROSS JOIN inf_sample z WHERE z.total<>0;
  INSERT INTO inf_rngnext SELECT nx,u FROM rngstep;
  UPDATE inf_sample SET u=COALESCE((SELECT u FROM inf_rngnext),0);
  UPDATE rng SET s=(SELECT s FROM inf_rngnext) WHERE EXISTS(SELECT 1 FROM inf_rngnext);
  DELETE FROM bus;
  INSERT INTO bus(stage,g,s,a,b)
  SELECT 'pick',0,0,u,total FROM inf_sample WHERE total<>0;
  UPDATE inf_sample SET r=COALESCE((SELECT res FROM bus WHERE stage='pick'),0);
  UPDATE inf_sample
     SET choice=CASE WHEN total=0 THEN 0 ELSE COALESCE(
       (SELECT MIN(t) FROM
          (SELECT t,SUM(v) OVER (
             ORDER BY t ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS cum FROM inf_pb)
        WHERE inf_sample.r<cum),26) END;

  INSERT INTO sample_log(step,si,p,in_tok,out_tok,total,u,r,rng_after)
  SELECT n.steps,c.si,c.p,c.token,z.choice,z.total,z.u,z.r,rng.s
    FROM inf_counter n CROSS JOIN inf_cur c CROSS JOIN inf_sample z CROSS JOIN rng;
  INSERT INTO sample_chars(si,ord,b)
  SELECT c.si,c.p,u.ch
    FROM inf_cur c CROSS JOIN inf_sample z JOIN uchars u ON u.i=z.choice
   WHERE z.choice<>26;
  UPDATE inf_cur
     SET token=(SELECT choice FROM inf_sample),
         active=CASE WHEN (SELECT choice FROM inf_sample)=26 THEN 0 ELSE 1 END
   WHERE EXISTS(SELECT 1 FROM inf_sample);
END;

-- 160 delivered ticks contain 122 active forward passes in the golden run.
WITH RECURSIVE ticks(n) AS (
  SELECT 1 UNION ALL SELECT n+1 FROM ticks WHERE n<160
)
INSERT INTO inf_tick SELECT n FROM ticks ORDER BY n;

-- Hash the actual generated sample byte stream, with one newline per sample.
CREATE TABLE inf_result(
  id INTEGER PRIMARY KEY CHECK(id=1),
  sample_hash INTEGER,
  logits_hash INTEGER,
  steps INTEGER NOT NULL
);
INSERT INTO inf_result(id,steps) SELECT 1,steps FROM inf_counter;
DELETE FROM fnvbytes;
WITH RECURSIVE samples(si) AS (
  SELECT 0 UNION ALL SELECT si+1 FROM samples WHERE si<19
), bytes AS (
  SELECT si,0 AS tail,ord,b FROM sample_chars
  UNION ALL
  SELECT si,1 AS tail,8 AS ord,10 AS b FROM samples
)
INSERT INTO fnvbytes(seq,b)
SELECT ROW_NUMBER() OVER (ORDER BY si,tail,ord),b FROM bytes ORDER BY si,tail,ord;
UPDATE inf_result SET sample_hash=(SELECT h FROM fnv_view ORDER BY n DESC LIMIT 1);

-- Hash every raw logit word as eight little-endian bytes.
DELETE FROM fnvbytes;
WITH RECURSIVE octet(k) AS (
  SELECT 0 UNION ALL SELECT k+1 FROM octet WHERE k<7
), bytes AS (
  SELECT l.step,l.t,o.k,(l.v >> (8*o.k)) & 255 AS b
    FROM logit_log l CROSS JOIN octet o
)
INSERT INTO fnvbytes(seq,b)
SELECT ROW_NUMBER() OVER (ORDER BY step,t,k),b FROM bytes ORDER BY step,t,k;
UPDATE inf_result SET logits_hash=(SELECT h FROM fnv_view ORDER BY n DESC LIMIT 1);

SELECT printf('LANE sql sample_hash=%016x logits_hash=%016x steps=%d',
              sample_hash,logits_hash,steps)
  FROM inf_result;
WITH RECURSIVE samples(si) AS (
  SELECT 0 UNION ALL SELECT si+1 FROM samples WHERE si<19
)
SELECT printf('SAMPLE %02d %s',si+1,COALESCE((
         SELECT group_concat(char(b),'' ORDER BY ord)
           FROM sample_chars c WHERE c.si=samples.si
       ),''))
  FROM samples ORDER BY si;
SELECT CASE
  WHEN printf('%016x',sample_hash)='0f6b22da7c9b715b'
   AND printf('%016x',logits_hash)='0610f72f01c199cb'
   AND steps=122
  THEN 'SQL_GATE=PASS'
  ELSE printf('SQL_GATE=FAIL sample_hash=%016x logits_hash=%016x steps=%d',
              sample_hash,logits_hash,steps) END
FROM inf_result;

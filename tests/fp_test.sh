#!/bin/bash
# Differential test: the SQL fp primitives (sql/fp_parts.sql) vs the
# C oracle vectors (reference/vectors.txt, emitted by reference/dump_main.c).
# Every lane must report fail=0 and the FNV known-answer must match.
# Run from anywhere:  bash tests/fp_test.sh
set -euo pipefail
cd "$(dirname "$0")/.."
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT

# The oracle prints RNG states as unsigned u64; convert to the signed
# int64 bit pattern SQLite works in.  All other lanes are signed already.
python3 - "$W" <<'PY'
import sys
w = sys.argv[1]
def s64(u):
    u = int(u)
    return u - (1 << 64) if u >= (1 << 63) else u
lanes = {'MUL': [], 'DIV1': [], 'EXP': [], 'ISQ': [], 'RNG': []}
for line in open('reference/vectors.txt'):
    p = line.split()
    if p and p[0] in lanes:
        lanes[p[0]].append(p[1:])
open(f'{w}/mul.csv', 'w').write('\n'.join(','.join(r) for r in lanes['MUL']) + '\n')
open(f'{w}/div.csv', 'w').write('\n'.join(','.join(r) for r in lanes['DIV1']) + '\n')
open(f'{w}/exp.csv', 'w').write('\n'.join(','.join(r) for r in lanes['EXP']) + '\n')
open(f'{w}/isq.csv', 'w').write('\n'.join(','.join(r) for r in lanes['ISQ']) + '\n')
open(f'{w}/rng.csv', 'w').write(
    '\n'.join(f"{s64(a)},{s64(b)},{u}" for a, b, u in lanes['RNG']) + '\n')
# FNV-1a 64 known answer computed independently here.
data = b"kayla\n" + (99516432383215).to_bytes(8, 'little') + \
       ((-3750763034362895579) % (1 << 64)).to_bytes(8, 'little')
h = 14695981039346656037
for byte in data:
    h = ((h ^ byte) * 1099511628211) % (1 << 64)
open(f'{w}/fnv_expect.txt', 'w').write(f"{h:016x}")
open(f'{w}/fnv_bytes.csv', 'w').write(
    '\n'.join(f"{i + 1},{b}" for i, b in enumerate(data)) + '\n')
PY

sqlite3 :memory: <<SQL | tee "$W/out.txt"
.bail on
.read sql/fp_parts.sql
.mode csv
CREATE TABLE vmul(a INTEGER, b INTEGER, expect INTEGER);
CREATE TABLE vdiv(b INTEGER, expect INTEGER);
CREATE TABLE vexp(x INTEGER, expect INTEGER);
CREATE TABLE visq(x INTEGER, expect INTEGER);
CREATE TABLE vrng(prev INTEGER, next INTEGER, uniform INTEGER);
.import $W/mul.csv vmul
.import $W/div.csv vdiv
.import $W/exp.csv vexp
.import $W/isq.csv visq
.import $W/rng.csv vrng
.import $W/fnv_bytes.csv fnvbytes
.mode list
INSERT INTO bus(stage, g, a, b) SELECT 'T', rowid, a, b FROM vmul;
SELECT 'MUL total=' || (SELECT count(*) FROM vmul) || ' fail=' ||
  (SELECT count(*) FROM vmul v JOIN bus ON bus.g = v.rowid WHERE bus.res <> v.expect);
INSERT INTO divjob SELECT rowid, b FROM vdiv;
SELECT 'DIV total=' || (SELECT count(*) FROM vdiv) || ' fail=' ||
  (SELECT count(*) FROM vdiv v JOIN div_view d ON d.gid = v.rowid WHERE d.q <> v.expect);
INSERT INTO expjob SELECT rowid, x FROM vexp;
SELECT 'EXP total=' || (SELECT count(*) FROM vexp) || ' fail=' ||
  (SELECT count(*) FROM vexp v JOIN exp_view e ON e.gid = v.rowid WHERE e.e <> v.expect);
INSERT INTO isqjob SELECT rowid, x FROM visq;
SELECT 'ISQ total=' || (SELECT count(*) FROM visq) || ' fail=' ||
  (SELECT count(*) FROM visq v JOIN isq_view q ON q.gid = v.rowid WHERE q.r <> v.expect);
INSERT INTO rngjob SELECT rowid, prev FROM vrng;
SELECT 'RNG total=' || (SELECT count(*) FROM vrng) || ' fail=' ||
  (SELECT count(*) FROM vrng v JOIN rngstep r ON r.gid = v.rowid
   WHERE r.nx <> v.next OR r.u <> v.uniform);
SELECT 'FNV ' || printf('%016x', (SELECT h FROM fnv_view ORDER BY n DESC LIMIT 1));
SELECT 'INVT ' || (SELECT q FROM divjob j JOIN div_view d ON d.gid = j.gid
                   WHERE j.b = 140737488355328 LIMIT 1);
SQL

FNV_EXPECT=$(cat "$W/fnv_expect.txt")
if grep -q ' fail=[1-9]' "$W/out.txt" || \
   ! grep -q "FNV $FNV_EXPECT" "$W/out.txt" || \
   ! grep -q 'INVT 562949953421312' "$W/out.txt"; then
  echo "FP_RESULT=FAIL"
  exit 1
fi
echo "FP_RESULT=PASS (all lanes bit-exact vs C oracle)"

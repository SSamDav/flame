These rwkv7 CSVs predate the init fix in flame/train.py (_reinit_fla_mixers).
68.6% of rwkv7_1M params were never initialised, so every number here is from a dead mixer.
Kept only as the record of the bug; do not cite.

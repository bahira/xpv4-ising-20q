#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-ising-20q
echo "== ASAN smoke =="
gcc -O1 -g -march=native -fsanitize=address,undefined -fopenmp xp_ising_20q.c -o /tmp/is_asan -lm
/tmp/is_asan smoke; echo "exit=$?"
echo "== -O3 full (2^20 states) =="
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_ising_20q.c -o /tmp/is_rel -lm
/tmp/is_rel; echo "exit=$?"

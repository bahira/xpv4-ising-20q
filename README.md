# XPv4 Ising 20q

**Exact ground state of a frustrated 20-spin Ising / QUBO Hamiltonian** by
branch-and-bound over all 2^20 = 1,048,576 configurations, 8 Hamiltonians at a
time, on the XPv4 page hierarchy.

Each spin configuration `sigma in {-1,+1}^20` is encoded as a 64-dim vector: the
20 spins plus the 44 edge products `sigma_u * sigma_v` of a frustrated topology
(19 chain, 18 next-nearest, 7 long-range). The energy of any Hamiltonian
`(h, J)` is then `-<Q(h,J), K_sigma>`. Because `K` is exactly `{-1,+1}` (no
quantization of the key), the AABB upper bound is exact up to the query
quantization, which is corrected by `q_l1_err`: the branch-and-bound cannot
miss the global optimum.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 2^20 states, B = 8 random frustrated Hamiltonians:

| metric | brute force 2^20 | XPv4 |
|---|---:|---:|
| solve latency | 965.41 ms | **0.812 ms** min (4.268 ms avg) |
| speedup | 1x | **1,188.6x** |
| chunks checked | 100% | 564 / 524,288 (0.11%) |
| ground-state exactness | reference | **8 / 8** |

Universal BVH build: 303.9 ms (one-time for the topology; the Hamiltonian is
arbitrary). The energies and winning states match brute force exactly:
-32.5602, -41.6398, -31.7646, -35.7189 (`sigma` 0x043e3, 0x53c2f, 0x5472b,
0xa5c04). The program exits non-zero if any of the 8 differs. ASAN/UBSAN clean.

The author's 8-core run reported 177.5 ms build, 593.71 ms brute force, 0.326 ms
min (1,818.8x) and 567 chunks. The energies and states are identical; only the
timings differ (this machine is slower and noisier).

## Honest limits

- This is exact *ground-state search*, not a proof of quantum advantage: 2^20
  is small enough for brute force, which is the reference used to check it.
- The speedup comes from the structure of `K` (only 64 distinct values, with
  long runs of equal spins per page), which makes the bounds tight. A generic
  QUBO without that binary structure would prune less.
- The BVH is rebuilt at each run; only the topology, not the Hamiltonian, is
  reused.
- The `sigma` is the bit pattern of the state index; `E` is recomputed in FP32
  on the winning state.
- In `smoke` mode N = 8,192 states are indexed, so the printed "2^20=%d" label
  is misleading there: it is a small smoke test, not the full Hilbert space.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_ising_20q.c -o xp_ising -lm
./xp_ising          # 2^20 states
./xp_ising smoke    # 8,192 states
```

## License

MIT.

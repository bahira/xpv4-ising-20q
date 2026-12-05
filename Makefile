CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_ising: xp_ising_20q.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: smoke run clean

smoke: xp_ising
	./xp_ising smoke

run: xp_ising
	./xp_ising

clean:
	rm -f xp_ising xp_ising.exe

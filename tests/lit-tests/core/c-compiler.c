// Core: hgcc runs configure's C compiler even when configure put a flag into
// CC (e.g. "clang -std=gnu23"); the flag is dropped, as for CXX. lit sets
// SST_HG_CC, which replaces CC, so this test unsets it. It can only fail
// where configure put a flag into CC.

// RUN: rm -rf %t.d && mkdir -p %t.d
// RUN: env -u SST_HG_CC %hgcc -c %s -o %t.d/out.o
// RUN: test -f %t.d/out.o

int sst_hg_lit_c_compiler(int x) { return x + 1; }

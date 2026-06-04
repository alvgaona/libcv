CC = cc
CXX = c++
CFLAGS = -Wall -Wextra -I.
CXXFLAGS = -Wall -Wextra -I.
LDLIBS = -lm

# libmat is required only by the geometry layer (CV_WITH_LINALG).
MAT_DIR ?= ../libmat

# Examples
EXAMPLES = $(patsubst %.c,%,$(wildcard examples/*.c))

# Tests
TESTS = $(patsubst %.c,%,$(wildcard tests/*.c))

# ZAP benchmarks
ZAP_BENCH_DIR = tests/bench/zap
ZAP_BENCHES = $(patsubst %.c,%,$(wildcard $(ZAP_BENCH_DIR)/*.c))

.PHONY: all examples test check bench clean

all: examples test

examples: $(EXAMPLES)

test: $(TESTS)

examples/%: examples/%.c cv.h
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

tests/%: tests/%.c cv.h
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

check: test
	@for t in $(TESTS); do echo "Running $$t..."; ./$$t || exit 1; done
	@echo "All tests passed!"

# ZAP benchmarks build with -O3
$(ZAP_BENCH_DIR)/%: $(ZAP_BENCH_DIR)/%.c $(ZAP_BENCH_DIR)/zap.h cv.h
	$(CC) $(CFLAGS) -O3 -o $@ $< $(LDLIBS)

bench: $(ZAP_BENCHES)
	@for b in $(ZAP_BENCHES); do echo "Running $$b..."; ./$$b || exit 1; done

clean:
	find examples tests -type f ! -name "*.c" ! -name "*.cpp" ! -name "*.h" -delete
	rm -rf examples/*.dSYM tests/*.dSYM

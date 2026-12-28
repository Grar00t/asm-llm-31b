.PHONY: all test clean

CC ?= cc

all: build/g4-run
	$(MAKE) -C g4_layer0
	$(MAKE) -C g4_layer_full
	$(MAKE) -C g4_forward

build/g4-run: src/g4_run.s g4_forward/g4_table.s
	@mkdir -p build
	$(CC) -nostdlib -static -no-pie -Wl,--build-id=none,-z,noexecstack -Ig4_forward -o $@ src/g4_run.s

tests/test_bf16_flush: tests/test_bf16_flush.c
	$(CC) -std=c11 -O2 -mavx2 -Wall -Wextra -Wpedantic -Werror $< -o $@

tests/test_x87_pow2: tests/test_x87_pow2.c
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror $< -lm -o $@

test: all tests/test_bf16_flush tests/test_x87_pow2
	./tests/test_bf16_flush
	./tests/test_x87_pow2
	sh tests/test_cli.sh ./build/g4-run
	@for bin in build/g4-run g4_layer0/g4_layer0 g4_layer_full/g4_layer_full g4_forward/g4_forward; do \
		if readelf -d "$$bin" 2>/dev/null | grep -q "(NEEDED)"; then \
			echo "FAIL: $$bin has dynamic dependencies" >&2; exit 1; \
		fi; \
		printf "STATIC_ELF_OK %s bytes=%s\n" "$$bin" "$$(wc -c < "$$bin")"; \
	done

clean:
	$(MAKE) -C g4_layer0 clean
	$(MAKE) -C g4_layer_full clean
	$(MAKE) -C g4_forward clean
	rm -rf build tests/test_bf16_flush tests/test_x87_pow2

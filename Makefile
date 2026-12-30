.PHONY: all test verify xray clean

CC ?= cc

all: build/g4-run
	$(MAKE) -C g4_layer0
	$(MAKE) -C g4_layer_full
	$(MAKE) -C g4_forward

build/g4-run: src/g4_run.s g4_forward/g4_table.s g4_forward/g4_q4_table.s
	@mkdir -p build
	$(CC) -c -Ig4_forward src/g4_run.s -o build/g4_run.o
	$(CC) -nostdlib -static -no-pie -Wl,--build-id=none,-z,noexecstack -o $@ build/g4_run.o

tests/test_bf16_flush: tests/test_bf16_flush.c
	$(CC) -std=c11 -O2 -mavx2 -Wall -Wextra -Wpedantic -Werror $< -o $@

tests/test_x87_pow2: tests/test_x87_pow2.c
	$(CC) -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror $< -lm -o $@

test: all tests/test_bf16_flush tests/test_x87_pow2
	./tests/test_bf16_flush
	./tests/test_x87_pow2
	sh tests/test_cli.sh ./build/g4-run
	python3 tests/test_layer5_fp64.py
	python3 tests/test_e2e_asm_pipeline.py
	@for bin in build/g4-run g4_layer0/g4_layer0 g4_layer_full/g4_layer_full g4_forward/g4_forward; do \
		if readelf -d "$$bin" 2>/dev/null | grep -q "(NEEDED)"; then \
			echo "FAIL: $$bin has dynamic dependencies" >&2; exit 1; \
		fi; \
		printf "STATIC_ELF_OK %s bytes=%s\n" "$$bin" "$$(wc -c < "$$bin")"; \
	done

verify:
	$(MAKE) clean
	$(MAKE) test
	@ldd_out="$$(ldd ./build/g4-run 2>&1 || true)"; \
	case "$$ldd_out" in *"not a dynamic executable"*) ;; *) echo "FAIL ldd: $$ldd_out" >&2; exit 1 ;; esac; \
	sha1="$$(sha256sum build/g4-run | awk '{print $$1}')"; \
	$(MAKE) clean >/dev/null; \
	$(MAKE) all >/dev/null; \
	sha2="$$(sha256sum build/g4-run | awk '{print $$1}')"; \
	if [ "$$sha1" != "$$sha2" ]; then \
		echo "FAIL non-reproducible build: $$sha1 != $$sha2" >&2; exit 1; \
	fi; \
	printf "REPRODUCIBLE_ELF=PASS sha256=%s bytes=%s ldd=not_a_dynamic_executable\n" "$$sha1" "$$(wc -c < build/g4-run)"

xray: build/g4-run
	@./build/g4-run --info
	@printf '\n--- ldd ./build/g4-run ---\n'
	@ldd ./build/g4-run 2>&1 || true
	@printf '\n--- ELF program headers (readelf -l) ---\n'
	@readelf -l ./build/g4-run | sed -n '/Program Headers:/,/^$$/p'
	@printf '\n--- Hot AVX2/FMA kernel disassembly (bf16_to_f32 + dot) ---\n'
	@objdump -d -M intel ./build/g4-run | awk '/<(bf16_to_f32|dot)>:/,/^$$/'

clean:
	$(MAKE) -C g4_layer0 clean
	$(MAKE) -C g4_layer_full clean
	$(MAKE) -C g4_forward clean
	rm -rf build tests/test_bf16_flush tests/test_x87_pow2

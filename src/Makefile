# tabcodec C core. Deterministic build: no -ffast-math / -Ofast anywhere; integer arithmetic throughout.
CC      ?= clang
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -fno-fast-math -ffp-contract=off -fPIC
PY      ?= python3
BUILD   := build
OBJS    := $(BUILD)/tc_util.o $(BUILD)/tc_model.o $(BUILD)/tc_jpeg.o $(BUILD)/tc_xz.o $(BUILD)/tc_codec.o
# vendored liblzma (xz 5.8.4, 0BSD): only the .xz stream encoder / decoder with LZMA2
XZ      := third_party/xz-5.8.4
XZL     := $(XZ)/src/liblzma
XZSRC   := $(addprefix $(XZL)/common/,common.c block_util.c easy_preset.c filter_common.c index.c stream_flags_common.c vli_size.c \
             block_encoder.c block_header_encoder.c easy_encoder.c filter_encoder.c filter_flags_encoder.c index_encoder.c \
             stream_encoder.c stream_flags_encoder.c vli_encoder.c block_decoder.c block_header_decoder.c filter_decoder.c \
             filter_flags_decoder.c index_decoder.c index_hash.c stream_decoder.c stream_flags_decoder.c vli_decoder.c) \
           $(addprefix $(XZL)/check/,check.c crc32_fast.c crc64_fast.c sha256.c) \
           $(addprefix $(XZL)/lz/,lz_encoder.c lz_encoder_mf.c lz_decoder.c) \
           $(addprefix $(XZL)/lzma/,lzma_encoder.c lzma_encoder_presets.c lzma_encoder_optimum_fast.c lzma_encoder_optimum_normal.c \
             fastpos_table.c lzma_decoder.c lzma2_encoder.c lzma2_decoder.c) \
           $(XZL)/rangecoder/price_table.c
XZOBJ   := $(patsubst $(XZ)/%.c,$(BUILD)/xz/%.o,$(XZSRC))
XZFLAGS := -O2 -std=gnu11 -fPIC -w -DHAVE_CONFIG_H -I$(XZ) -I$(XZL)/api -I$(XZL)/common -I$(XZL)/check -I$(XZL)/lz \
           -I$(XZL)/rangecoder -I$(XZL)/lzma -I$(XZL)/delta -I$(XZL)/simple -I$(XZ)/src/common
WEIGHTS := ../weights/fastC-int-v1 ../weights/v2cb-w8-v2
UNAME   := $(shell uname)
ifeq ($(UNAME),Darwin)
LDBLAS  := -framework Accelerate -framework Metal -framework Foundation
OBJS    += $(BUILD)/tc_metal.o
CFLAGS  += -DTC_METAL
CFLAGS  += -DACCELERATE_NEW_LAPACK
endif

all: $(BUILD)/libtabc.dylib $(BUILD)/tabc $(addsuffix /model.bin,$(WEIGHTS))

$(BUILD)/xz/%.o: $(XZ)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(XZFLAGS) -c $< -o $@
$(BUILD)/tc_xz.o $(BUILD)/tc_codec.o: tc_xz.h | $(BUILD)
$(BUILD)/tc_xz.o: tc_xz.c
	$(CC) $(CFLAGS) -I$(XZL)/api -c $< -o $@
$(BUILD)/tc_metal.o: tc_metal.m tc_metal_kernels.h tc_codec.h tc_model.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -fPIC -Wall -Wno-unused-parameter -c $< -o $@
$(BUILD)/%.o: %.c *.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD):
	mkdir -p $(BUILD)
$(BUILD)/libtabc.dylib: $(OBJS) $(XZOBJ)
	$(CC) -dynamiclib $(OBJS) $(XZOBJ) -o $@ -lpthread $(LDBLAS)
$(BUILD)/tabc: tabc.c $(OBJS) $(XZOBJ)
	$(CC) $(CFLAGS) tabc.c $(OBJS) $(XZOBJ) -o $@ -lpthread $(LDBLAS)
../weights/%/model.bin: ../weights/%/model.npz export_model.py
	$(PY) export_model.py $< $@

test: all
	$(PY) tests/test_model.py
	TC_NO_BLAS=1 $(PY) tests/test_model.py
	$(PY) tests/test_model.py --checker
	TC_NO_BLAS=1 $(PY) tests/test_model.py --checker
	$(PY) tests/test_model.py --w8
	TC_NO_BLAS=1 $(PY) tests/test_model.py --w8
	$(PY) tests/test_model.py --checker --w8
	TC_NO_BLAS=1 $(PY) tests/test_model.py --checker --w8

clean:
	rm -rf $(BUILD)
.PHONY: all test clean
bench_metal: tests/bench_metal.m tc_metal.m tc_metal_kernels.h $(OBJS) $(XZOBJ)
	$(CC) -O2 -fobjc-arc -Wno-unused-parameter -DTC_METAL tests/bench_metal.m $(filter-out $(BUILD)/tc_metal.o,$(OBJS)) $(XZOBJ) -o $(BUILD)/bench_metal -lpthread $(LDBLAS)
.PHONY: bench_metal

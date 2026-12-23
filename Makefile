CC      ?= gcc
CFLAGS  := -std=c11 -O3 -Wall -Wextra -Werror -Iinclude
LDFLAGS := -lm -lpthread -ldl

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
    CFLAGS += -mavx2 -mfma -mf16c
else ifeq ($(UNAME_M),aarch64)
    CFLAGS += -march=armv8.2-a+dotprod+fp16
endif

LIB_SRCS := \
	src/qpixel_config.c \
	src/qpixel_quant.c \
	src/qpixel_expert_cache.c \
	src/qpixel_backend_cpu.c \
	src/qpixel_backend_npu_litert.c \
	src/qpixel_loader.c \
	src/qpixel_model.c \
	src/qpixel_cluster.c \
	src/qpixel_tokenizer.c \
	src/qpixel_sampler.c

BUILD_DIR := build
LIB_OBJS  := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(LIB_SRCS))

.PHONY: all test clean run-demo

all: $(BUILD_DIR)/qpixel_cli $(BUILD_DIR)/test_qpixel

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/qpixel_cli: $(LIB_OBJS) src/main.c
	$(CC) $(CFLAGS) $(LIB_OBJS) src/main.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_qpixel: $(LIB_OBJS) tests/test_qpixel.c
	$(CC) $(CFLAGS) $(LIB_OBJS) tests/test_qpixel.c -o $@ $(LDFLAGS)

test: all
	python3 tools/generate_test_model.py --out $(BUILD_DIR)/tiny_qwen4.qpix
	./$(BUILD_DIR)/test_qpixel $(BUILD_DIR)/tiny_qwen4.qpix

run-demo: all
	python3 tools/generate_test_model.py --out $(BUILD_DIR)/tiny_qwen4.qpix
	./$(BUILD_DIR)/qpixel_cli --plan all
	./$(BUILD_DIR)/qpixel_cli --model $(BUILD_DIR)/tiny_qwen4.qpix --backend npu-sim --tokens 24 --prompt "Hello Pixel 11 Pro"

clean:
	rm -rf $(BUILD_DIR)

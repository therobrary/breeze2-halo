ROCM_PATH ?= /usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel
HIPCC ?= hipcc
AR ?= ar
ARCH ?= gfx1151
HIPFLAGS ?= --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Wno-unused-value -Werror -I$(ROCM_PATH)/include
LDFLAGS ?= -L$(ROCM_PATH)/lib -lhipblaslt -lamdhip64 -lz

.PHONY: all clean
all: libhalo_breeze.a test_text_enc test_backbone test_depth test_codec

breeze_ops.o: breeze_ops.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

breeze_engine.o: breeze_engine.hip halo_breeze.h text_encoder.hip backbone_engine.hip depth_engine.hip codec_engine.hip safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

libhalo_breeze.a: breeze_ops.o breeze_engine.o
	$(AR) rcs $@ $^

test_text_enc.o: test_text_enc.hip text_encoder.hip safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_text_enc: test_text_enc.o libhalo_breeze.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_backbone.o: test_backbone.hip backbone_engine.hip safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_backbone: test_backbone.o libhalo_breeze.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_depth.o: test_depth.hip depth_engine.hip safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_depth: test_depth.o libhalo_breeze.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

test_codec.o: test_codec.hip codec_engine.hip safetensors_io.h
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

test_codec: test_codec.o libhalo_breeze.a
	$(HIPCC) --offload-arch=$(ARCH) -O3 -std=c++17 -Wall -Wextra -Werror $^ -o $@ $(LDFLAGS)

clean:
	rm -f *.o *.a test_text_enc test_backbone test_depth test_codec

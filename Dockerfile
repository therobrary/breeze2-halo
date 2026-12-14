FROM rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    ROCM_PATH=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel \
    PATH=/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/* && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal

WORKDIR /build
COPY kernels/ kernels/
RUN make -C kernels clean && make -C kernels libhalo_breeze.a

COPY server/ server/
ENV HALO_KERNELS_DIR=/build/kernels \
    HALO_ROCM_LIB=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib

RUN cd server && RUSTFLAGS="-C target-cpu=znver5" cargo build --release

FROM rocm102-min:gfx1151

COPY --from=builder /build/server/target/release/breeze2-halo /usr/local/bin/breeze2-halo

ENV LD_LIBRARY_PATH=/opt/rocm-min/lib \
    HSA_USE_SVM=0 \
    ROCBLAS_USE_HIPBLASLT=1 \
    HALO_MODEL_DIR=/models \
    HALO_PORT=8000

EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/breeze2-halo"]

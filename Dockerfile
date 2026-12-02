FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG BUILD_JOBS=2
ARG CUDA_ARCH=75

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      git \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sfn /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp \
    && cmake -S /opt/llama.cpp -B /opt/llama.cpp/build \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/usr/local/cuda/lib64/stubs \
      -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/llama.cpp/build \
      --target llama-server \
      --parallel "${BUILD_JOBS}"

EXPOSE 8080

ENTRYPOINT ["/opt/llama.cpp/build/bin/llama-server"]
CMD ["--model", "/models/LFM3-1.7B-Q4_K_M.gguf", \
     "--lora", "/models/LFM3-1.7B-harbor-opencode-lora-F16.gguf", \
     "--n-gpu-layers", "99", \
     "--ctx-size", "16384", \
     "--parallel", "1", \
     "--slot-save-path", "/kv-cache", \
     "--cache-type-k", "q8_0", \
     "--cache-type-v", "q8_0", \
     "--host", "0.0.0.0", \
     "--port", "8080"]

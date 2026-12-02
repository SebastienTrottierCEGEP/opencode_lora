#!/usr/bin/env bash
set -Eeuo pipefail

readonly PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly BASE_REPO="LiquidAI/LFM3-1.7B-GGUF"
readonly BASE_REVISION="cd0c74c575b5c416f3011b5b4c298077f26ca8c2"
readonly BASE_FILE="LFM3-1.7B-Q4_K_M.gguf"
readonly BASE_SHA256="3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"
readonly ADAPTER_REPO="harness-hub/LFM3-1.7B-opencode-GGUF"
readonly ADAPTER_REVISION="d8b61724660b96ff9033be6393b16b3404d00fc8"
readonly ADAPTER_FILE="LFM3-1.7B-harbor-opencode-lora-F16.gguf"
readonly ADAPTER_SHA256="5bd0ad64448be4eb52b8bd328955af5ae000903a39284f36927d9a6fc89ab517"
readonly SERVER_PORT="8080"
readonly CONTEXT_SIZE="16384"
readonly BUILD_BACKEND="${BUILD_BACKEND:-docker}"
readonly CUDA_ARCH="${CUDA_ARCH:-75}"
readonly IMAGE_TAG="${LLAMA_CPP_IMAGE:-opencode-lora-llama-server:local}"
readonly CONTAINER_NAME="opencode-lora-$BASHPID"

cache_base="${XDG_CACHE_HOME:-${HOME:?HOME must be set}/.cache}"
readonly CACHE_ROOT="${OPENCODE_LORA_CACHE:-$cache_base/opencode-lora}"
readonly MODEL_DIR="$CACHE_ROOT/models"
readonly KV_CACHE_DIR="$CACHE_ROOT/kv-cache"
readonly KV_SNAPSHOT_NAME="opencode-slot-0.bin"
readonly KV_PENDING_NAME="opencode-slot-0.pending.bin"
readonly KV_SNAPSHOT="$KV_CACHE_DIR/$KV_SNAPSHOT_NAME"
readonly KV_PENDING="$KV_CACHE_DIR/$KV_PENDING_NAME"
readonly LLAMA_CPP_DIR="$CACHE_ROOT/llama.cpp"
readonly BUILD_DIR="$LLAMA_CPP_DIR/build-cuda"
readonly SERVER_BIN="$BUILD_DIR/bin/llama-server"
readonly SERVER_LOG="$CACHE_ROOT/llama-server.log"
readonly BASE_MODEL="$MODEL_DIR/$BASE_FILE"
readonly ADAPTER="$MODEL_DIR/$ADAPTER_FILE"

die() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

[[ "$BUILD_BACKEND" == "docker" || "$BUILD_BACKEND" == "host" ]] ||
  die "BUILD_BACKEND must be 'docker' or 'host'."
[[ "$CACHE_ROOT" == /* ]] || die "OPENCODE_LORA_CACHE must be an absolute path."

missing=()
for command_name in opencode curl sha256sum; do
  command -v "$command_name" >/dev/null 2>&1 || missing+=("$command_name")
done
if [[ "$BUILD_BACKEND" == "docker" ]]; then
  command -v docker >/dev/null 2>&1 || missing+=("docker")
else
  if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
  fi
  for command_name in git cmake c++ nvcc; do
    command -v "$command_name" >/dev/null 2>&1 || missing+=("$command_name")
  done
  if ! command -v make >/dev/null 2>&1 && ! command -v ninja >/dev/null 2>&1; then
    missing+=("make or ninja")
  fi
fi
if ((${#missing[@]} > 0)); then
  printf 'Missing required tools: %s\n' "${missing[*]}" >&2
  if [[ "$BUILD_BACKEND" == "docker" ]]; then
    die "Install OpenCode and Docker with NVIDIA Container Toolkit support, then retry."
  fi
  die "Install OpenCode, Git, CMake, a C++ build toolchain, and the NVIDIA CUDA Toolkit (including nvcc), then retry."
fi
if [[ "$BUILD_BACKEND" == "docker" ]] && ! docker info >/dev/null 2>&1; then
  die "Docker is installed but its daemon is unavailable or inaccessible."
fi

build_jobs="${BUILD_JOBS:-2}"
[[ "$build_jobs" =~ ^[1-9][0-9]*$ ]] || die "BUILD_JOBS must be a positive integer."
[[ "$CUDA_ARCH" =~ ^[0-9]{2,3}$ ]] || die "CUDA_ARCH must be a CUDA compute capability number such as 75."

mkdir -p -- "$MODEL_DIR" "$KV_CACHE_DIR" "$CACHE_ROOT"

download_verified() {
  local repository="$1"
  local revision="$2"
  local filename="$3"
  local expected_sha256="$4"
  local destination="$5"
  local partial="${destination}.part"
  local url="https://huggingface.co/$repository/resolve/$revision/$filename?download=true"

  if [[ -f "$destination" ]] &&
    printf '%s  %s\n' "$expected_sha256" "$destination" | sha256sum --check --status -; then
    printf 'Using cached %s\n' "$filename"
    return
  fi

  if [[ -e "$destination" ]]; then
    printf 'Cached file failed SHA-256 verification; replacing %s\n' "$destination" >&2
    rm -f -- "$destination"
  fi
  printf 'Downloading %s from %s\n' "$filename" "$repository"
  curl --fail --location --retry 3 --continue-at - --output "$partial" "$url"
  printf '%s  %s\n' "$expected_sha256" "$partial" | sha256sum --check --status - ||
    die "SHA-256 verification failed for $filename; partial download remains at $partial."
  mv -- "$partial" "$destination"
}

if [[ "$BUILD_BACKEND" == "docker" ]]; then
  printf 'Building CUDA llama-server image %s\n' "$IMAGE_TAG"
  docker build \
    --build-arg "BUILD_JOBS=$build_jobs" \
    --build-arg "CUDA_ARCH=$CUDA_ARCH" \
    --tag "$IMAGE_TAG" \
    --file "$PROJECT_DIR/Dockerfile" \
    "$PROJECT_DIR"
  printf 'Checking NVIDIA GPU access from Docker\n'
  if ! docker run --rm --gpus all "$IMAGE_TAG" --version >/dev/null 2>"$SERVER_LOG"; then
    cat "$SERVER_LOG" >&2
    die "Docker cannot access the NVIDIA driver/GPU. Configure NVIDIA Container Toolkit or Docker Desktop GPU support, then retry."
  fi
else
  if [[ ! -d "$LLAMA_CPP_DIR" ]]; then
    printf 'Cloning llama.cpp into %s\n' "$LLAMA_CPP_DIR"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP_DIR"
  elif [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
    die "$LLAMA_CPP_DIR exists but is not a llama.cpp Git checkout; move it or set OPENCODE_LORA_CACHE."
  fi

  printf 'Configuring llama.cpp with CUDA support\n'
  cmake_args=(-S "$LLAMA_CPP_DIR" -B "$BUILD_DIR" -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" -DCMAKE_BUILD_TYPE=Release)
  if ! command -v make >/dev/null 2>&1 && command -v ninja >/dev/null 2>&1; then
    cmake_args+=(-G Ninja)
  fi
  cmake "${cmake_args[@]}"
  cmake --build "$BUILD_DIR" --target llama-server --parallel "$build_jobs"
  [[ -x "$SERVER_BIN" ]] || die "Build completed but llama-server was not found at $SERVER_BIN."
fi

download_verified "$BASE_REPO" "$BASE_REVISION" "$BASE_FILE" "$BASE_SHA256" "$BASE_MODEL"
download_verified "$ADAPTER_REPO" "$ADAPTER_REVISION" "$ADAPTER_FILE" "$ADAPTER_SHA256" "$ADAPTER"

printf 'Starting llama-server with %s (logs: %s)\n' "$BUILD_BACKEND" "$SERVER_LOG"
if [[ "$BUILD_BACKEND" == "docker" ]]; then
  docker run --rm \
    --name "$CONTAINER_NAME" \
    --gpus all \
    --publish "127.0.0.1:$SERVER_PORT:$SERVER_PORT" \
    --mount "type=bind,source=$MODEL_DIR,target=/models,readonly" \
    --mount "type=bind,source=$KV_CACHE_DIR,target=/kv-cache" \
    "$IMAGE_TAG" \
    >"$SERVER_LOG" 2>&1 &
else
  "$SERVER_BIN" \
    --model "$BASE_MODEL" \
    --lora "$ADAPTER" \
    --n-gpu-layers 99 \
    --ctx-size "$CONTEXT_SIZE" \
    --parallel 1 \
    --slot-save-path "$KV_CACHE_DIR" \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --host 127.0.0.1 \
    --port "$SERVER_PORT" \
    >"$SERVER_LOG" 2>&1 &
fi
server_pid=$!

cleanup() {
  if curl --silent --fail \
    --request POST \
    --header 'Content-Type: application/json' \
    --data "{\"filename\":\"$KV_PENDING_NAME\"}" \
    "http://127.0.0.1:$SERVER_PORT/slots/0?action=save" \
    >"$KV_CACHE_DIR/save-response.json"; then
    saved_tokens=$(sed -n 's/.*"n_saved":[[:space:]]*\([0-9][0-9]*\).*/\1/p' \
      "$KV_CACHE_DIR/save-response.json")
    if [[ "$saved_tokens" =~ ^[1-9][0-9]*$ && -f "$KV_PENDING" ]]; then
      if mv -f -- "$KV_PENDING" "$KV_SNAPSHOT"; then
        printf 'Saved %s KV tokens to %s\n' "$saved_tokens" "$KV_SNAPSHOT"
      else
        printf 'Warning: failed to promote the new KV snapshot; keeping any previous snapshot.\n' >&2
        rm -f -- "$KV_PENDING"
      fi
    else
      printf 'No reusable KV tokens to save; retaining any previous snapshot.\n'
      rm -f -- "$KV_PENDING"
    fi
    rm -f -- "$KV_CACHE_DIR/save-response.json"
  else
    printf 'Warning: failed to save the KV cache before shutdown; the next run will start without a new snapshot.\n' >&2
    rm -f -- "$KV_PENDING" "$KV_CACHE_DIR/save-response.json"
  fi
  if [[ "$BUILD_BACKEND" == "docker" ]]; then
    docker stop --time 10 "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  if [[ -n "${server_pid:-}" ]] && kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

deadline=$((SECONDS + 180))
until curl --silent --fail "http://127.0.0.1:$SERVER_PORT/health" >/dev/null; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    wait "$server_pid" || true
    tail -n 60 "$SERVER_LOG" >&2
    die "llama-server stopped before becoming ready. Check the log above."
  fi
  if ((SECONDS >= deadline)); then
    tail -n 60 "$SERVER_LOG" >&2
    die "llama-server did not become ready within 180 seconds."
  fi
  sleep 1
done

if [[ -f "$KV_SNAPSHOT" ]]; then
  printf 'Restoring saved KV cache from %s\n' "$KV_SNAPSHOT"
  if restore_response=$(curl --fail --silent --show-error \
    --request POST \
    --header 'Content-Type: application/json' \
    --data "{\"filename\":\"$KV_SNAPSHOT_NAME\"}" \
    "http://127.0.0.1:$SERVER_PORT/slots/0?action=restore"); then
    restored_tokens=$(printf '%s' "$restore_response" |
      sed -n 's/.*"n_restored":[[:space:]]*\([0-9][0-9]*\).*/\1/p')
    if [[ "$restored_tokens" =~ ^[1-9][0-9]*$ ]]; then
      printf 'Restored %s KV tokens from the previous run\n' "$restored_tokens"
    else
      printf 'Warning: server did not restore any KV tokens; starting with an empty cache. Response: %s\n' \
        "$restore_response" >&2
    fi
  else
    printf 'Warning: could not restore the saved KV cache; starting with an empty cache. Check model/build compatibility or remove %s.\n' \
      "$KV_SNAPSHOT" >&2
  fi
fi

printf 'llama-server is ready. Launching OpenCode in %s\n' "$PROJECT_DIR"
opencode "$PROJECT_DIR"

# Builder stages are generated from Dockerfile.build.
# Run python tools/docker/builder/sync_dockerfile.py after changing them.
# Optional named BuildKit context: --build-context runtime-profiles=/path/to/profiles
ARG CUDA_BUILD_IMAGE=nvcr.io/nvidia/cuda@sha256:4b9ed5fa8361736996499f64ecebf25d4ec37ff56e4d11323ccde10aa36e0c43
ARG CUDA_RUNTIME_IMAGE=nvcr.io/nvidia/cuda@sha256:e711c99333fdfe8ae1e677b4972be6c5021f0128a1d31f775c7e58d88921b6a9

FROM ${CUDA_RUNTIME_IMAGE} AS builder-deps
RUN apt-get update \
    && apt-get install -y --no-install-recommends binutils curl python3-venv \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/dexinf-venv/bin:${PATH}" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN python3 -m venv /opt/dexinf-venv \
    && python -m pip install --no-cache-dir 'torch==2.11.0+cu128' \
        --index-url https://download.pytorch.org/whl/cu128
WORKDIR /opt/dexinf
COPY LICENSE README.md pyproject.toml ./
COPY dexinf/ dexinf/
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN python -m pip install --no-cache-dir .

FROM ${CUDA_BUILD_IMAGE} AS native-build
ARG BUILD_JOBS=8
ARG DM1_CUDA_ARCHITECTURES=89
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates cmake curl \
        nlohmann-json3-dev pkg-config python3 \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/dexinf-venv/bin:/root/.cargo/bin:${PATH}" \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY --from=builder-deps /opt/dexinf-venv/ /opt/dexinf-venv/
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG RUSTUP_DIST_SERVER=https://static.rust-lang.org
ARG RUSTUP_UPDATE_ROOT=https://static.rust-lang.org/rustup
# FLA imports packaging without declaring it as a dependency.
RUN python -m pip install --no-cache-dir 'triton==3.6.0' 'fla-core==0.5.2' 'packaging==26.0' \
    && curl -fsSL https://sh.rustup.rs -o /tmp/rustup.sh \
    && sh /tmp/rustup.sh -y --default-toolchain 1.97.1 --profile minimal \
    && rm /tmp/rustup.sh
WORKDIR /opt/dexinf
COPY Cargo.toml Cargo.lock ./
COPY dexinf/ dexinf/
COPY runtime/ runtime/
COPY tests/native/ tests/native/
COPY tests/fixtures/ tests/fixtures/
RUN site="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && cmake -S runtime/native/dm1 -B /tmp/dm1-build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="${DM1_CUDA_ARCHITECTURES}" \
        -DPython3_EXECUTABLE="$(command -v python)" \
        -DLIBTORCH_ROOT="$site/torch" -DNVIDIA_ROOT="$site/nvidia" \
    && cmake --build /tmp/dm1-build --parallel "${BUILD_JOBS}" \
    && cargo build --release --locked --jobs "${BUILD_JOBS}" --features dm1 -p dexinf-runtime

FROM native-build AS builder
RUN apt-get update \
    && apt-get install -y --no-install-recommends git git-lfs ninja-build \
    && rm -rf /var/lib/apt/lists/* \
    && install -D -m 0755 /opt/dexinf/target/release/dexinf /opt/dexinf-native/dm1/dexinf \
    && install -D -m 0755 /tmp/dm1-build/libdexinf_dm1.so /opt/dexinf-native/dm1/libdexinf_dm1.so \
    && rm -rf /opt/dexinf/target /tmp/dm1-build
COPY LICENSE README.md pyproject.toml ./
COPY tools/ tools/
RUN python -m pip install --no-cache-dir '.[hub,pi05,train]'
ENV CUDA_ROOT=/usr/local/cuda \
    DEXINF_RUNTIME_SOURCE=/opt/dexinf \
    DEXINF_DM1_RUNTIME=/opt/dexinf-native/dm1/dexinf \
    DEXINF_DM1_LIBRARY=/opt/dexinf-native/dm1/libdexinf_dm1.so
ENTRYPOINT ["python", "-m", "dexinf"]
CMD ["--help"]

FROM scratch AS runtime-profiles
COPY LICENSE /LICENSE

FROM runtime-profiles AS selected-runtime-profiles

FROM ${CUDA_RUNTIME_IMAGE} AS runtime-deps
ARG UBUNTU_APT_MIRROR=https://archive.ubuntu.com/ubuntu
RUN --mount=type=tmpfs,target=/mnt/apt \
    for suite in noble noble-updates noble-security; do \
        printf 'deb [signed-by=/usr/share/keyrings/ubuntu-archive-keyring.gpg] %s %s main\n' \
            "$UBUNTU_APT_MIRROR" "$suite"; \
    done > /mnt/apt/ubuntu.list \
    && apt-get -o Dir::Etc::sourcelist=/mnt/apt/ubuntu.list -o Dir::Etc::sourceparts=- \
        -o Acquire::Languages=none -o Acquire::Retries=2 -o Acquire::https::Timeout=30 update \
    && apt-get -o Dir::Etc::sourcelist=/mnt/apt/ubuntu.list -o Dir::Etc::sourceparts=- \
        -o Acquire::Retries=2 -o Acquire::https::Timeout=30 install -y --no-install-recommends binutils libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONPATH=/opt/dexinf/python \
    PYTHONDONTWRITEBYTECODE=1

FROM runtime-deps AS validated-runtime-profiles
RUN --mount=type=bind,from=selected-runtime-profiles,target=/mnt/profiles \
    --mount=type=bind,source=tools/docker/runtime/prepare_profiles.py,target=/tmp/prepare_profiles.py \
    python3 /tmp/prepare_profiles.py --validate-context /mnt/profiles --out /opt/prepared-runtime-profiles

FROM runtime-deps AS runtime
WORKDIR /opt/dexinf
RUN --mount=type=bind,target=/mnt/dexinf-source \
    --mount=type=bind,from=native-build,source=/opt/dexinf-venv,target=/mnt/builder-venv \
    python3 /mnt/dexinf-source/tools/docker/runtime/stage_runtime.py \
        /mnt/dexinf-source /mnt/builder-venv /opt/dexinf
COPY --from=native-build /opt/dexinf/target/release/dexinf /opt/dexinf-native/dm1/dexinf
COPY --from=native-build /tmp/dm1-build/libdexinf_dm1.so /opt/dexinf-native/dm1/libdexinf_dm1.so
COPY --from=validated-runtime-profiles /opt/prepared-runtime-profiles/ /opt/dexinf-runtime/profiles/
ENV DEXINF_DM1_RUNTIME=/opt/dexinf-native/dm1/dexinf \
    DEXINF_DM1_LIBRARY=/opt/dexinf-native/dm1/libdexinf_dm1.so
COPY --chmod=0755 tools/docker/runtime/start.sh /usr/local/bin/dexinf
COPY --chmod=0755 tools/docker/runtime/dm1-checkpoint.sh /usr/local/bin/serve-checkpoint
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/dexinf"]
CMD ["serve", "--bundle", "/bundle", "--host", "0.0.0.0"]

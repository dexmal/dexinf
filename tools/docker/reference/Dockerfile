ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
RUN --mount=type=bind,source=opendm,target=/mnt/opendm \
    --mount=type=bind,source=wheels,target=/mnt/wheels \
    --mount=type=tmpfs,target=/mnt/git-config \
    export GIT_CONFIG_GLOBAL=/mnt/git-config/config \
    && git config --global --add safe.directory /mnt/opendm \
    && git config --global --add safe.directory /mnt/opendm/.git \
    && revision=8798d7e1d521b2d8571a5e64609c0bed17e5a94b \
    && test "$(git -C /mnt/opendm rev-parse HEAD)" = "$revision" \
    && dirty=$(git --no-optional-locks -C /mnt/opendm status --porcelain -- opendm pyproject.toml) \
    && test -z "$dirty" \
    && rm -rf /opt/opendm \
    && git init -q /opt/opendm \
    && git -C /opt/opendm fetch -q --depth=1 --no-tags /mnt/opendm HEAD \
    && git -C /opt/opendm checkout -q --detach "$revision" \
    && /opt/conda/envs/opendm/bin/python -m pip install --no-cache-dir --force-reinstall --no-deps --no-index /mnt/wheels/dexinf-*.whl
ENV PATH=/opt/conda/envs/opendm/bin:$PATH \
    PYTHONPATH=/opt/opendm \
    DEXINF_OPENDM_SOURCE=/opt/opendm \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TZ=Asia/Shanghai

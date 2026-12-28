# Supply an immutable CUDA/PyTorch image digest with compatible Python >=3.10.
# Checkout OpenDM separately and mount it at /opt/opendm at build/run time.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /opt/dexinf
COPY LICENSE pyproject.toml README.md /opt/dexinf/
COPY dexinf /opt/dexinf/dexinf
RUN python -m pip install --no-cache-dir -e /opt/dexinf
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEXINF_OPENDM_SOURCE=/opt/opendm
ENTRYPOINT ["python", "-m", "dexinf"]

# syntax=docker/dockerfile:1.7
ARG PYTORCH_IMAGE=pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel@sha256:39236c0ad9c66baecf01bb2e4f5562543c5b336c0c785887798775d6d6fdbf9a
FROM ${PYTORCH_IMAGE}

ARG UV_VERSION=0.8.15
ARG MILVUS_VERSION=2.6.15
ARG MILVUS_DEB_SHA256=530ef069402a89d7c84929df7850e6c2397a564b20fe66b5d9f9f938705f7e27
ARG ETCD_VERSION=3.5.25
ARG ETCD_TARBALL_SHA256=168af82b59772e1811a9af7b358d42f5c6df44e0d9767afb006ecf12c4bbd607
ARG MINIO_RELEASE=RELEASE.2024-12-18T13-15-44Z
ARG MINIO_BINARY_SHA256=88182336ab5793488f2caad54846056b330f0dcb5c488b60d52434beeebae3ca

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    PATH=/opt/scholar-search-rl/.venv/bin:/opt/etcd:/opt/milvus-root/usr/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/milvus-root/usr/lib/milvus:${LD_LIBRARY_PATH}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates curl git jq lsof numactl openssh-client patch pciutils rsync supervisor tini \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir "uv==${UV_VERSION}"

RUN curl --fail --location --retry 5 \
        "https://github.com/etcd-io/etcd/releases/download/v${ETCD_VERSION}/etcd-v${ETCD_VERSION}-linux-amd64.tar.gz" \
        --output /tmp/etcd.tar.gz \
    && echo "${ETCD_TARBALL_SHA256}  /tmp/etcd.tar.gz" | sha256sum --check --strict \
    && mkdir -p /opt/etcd \
    && tar -xzf /tmp/etcd.tar.gz --strip-components=1 -C /opt/etcd \
        "etcd-v${ETCD_VERSION}-linux-amd64/etcd" \
        "etcd-v${ETCD_VERSION}-linux-amd64/etcdctl" \
    && rm /tmp/etcd.tar.gz

RUN curl --fail --location --retry 5 \
        "https://dl.min.io/server/minio/release/linux-amd64/archive/minio.${MINIO_RELEASE}" \
        --output /usr/local/bin/minio \
    && echo "${MINIO_BINARY_SHA256}  /usr/local/bin/minio" | sha256sum --check --strict \
    && chmod 0755 /usr/local/bin/minio

RUN curl --fail --location --retry 5 \
        "https://github.com/milvus-io/milvus/releases/download/v${MILVUS_VERSION}/milvus_${MILVUS_VERSION}-1_amd64.deb" \
        --output /tmp/milvus.deb \
    && echo "${MILVUS_DEB_SHA256}  /tmp/milvus.deb" | sha256sum --check --strict \
    && mkdir -p /opt/milvus-root \
    && dpkg-deb --extract /tmp/milvus.deb /opt/milvus-root \
    && rm /tmp/milvus.deb

WORKDIR /opt/scholar-search-rl
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project --python 3.12 --group dev --group trainer

COPY . .
RUN uv sync --frozen --python 3.12 --group dev --group trainer \
    && src/s2cs/trainer/vendor_setup.sh \
    && python -c "import importlib.util; required=('verl','sglang','peft','transformers','flash_attn','flashinfer'); missing=[name for name in required if importlib.util.find_spec(name) is None]; assert not missing, f'missing trainer modules: {missing}'" \
    && python -c "from verl.utils.fsdp_utils import collect_merged_lora_params; assert callable(collect_merged_lora_params)" \
    && python -m pytest -q tests/trainer/test_seal_loss.py tests/trainer/test_s2cs_tool.py \
    && python -m compileall -q -x '/trainer/vendor/' src scripts \
    && python -m compileall -q src/s2cs/trainer/vendor/verl_patched/verl

COPY deploy/vast/supervisord.conf /etc/supervisor/conf.d/s2cs.conf
RUN chmod 0755 deploy/vast/entrypoint.sh deploy/vast/onstart.sh deploy/vast/bin/*.sh \
    && mkdir -p /workspace

WORKDIR /workspace
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/scholar-search-rl/deploy/vast/entrypoint.sh"]

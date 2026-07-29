#!/usr/bin/env bash
set -euo pipefail

readonly RELINK_ROOT="/opt/milvus-relink"
readonly SOURCE_ROOT="${RELINK_ROOT}/source"
readonly MILVUS_ROOT="/opt/milvus-root"
readonly MILVUS_LIB="${MILVUS_ROOT}/usr/lib/milvus"
readonly INPUT_ROOT="/opt/milvus-relink-input"
readonly PATCH_PATH="${INPUT_ROOT}/milvus-v2.6.15-loopback.patch"

require_exact_inputs() {
  local variable
  for variable in \
    MILVUS_VERSION \
    MILVUS_DEB_SHA256 \
    MILVUS_SOURCE_COMMIT \
    MILVUS_SOURCE_TARBALL_SHA256 \
    MILVUS_STORAGE_COMMIT \
    MILVUS_STORAGE_TARBALL_SHA256 \
    MILVUS_COMMON_COMMIT \
    MILVUS_COMMON_TARBALL_SHA256 \
    ARROW_COMMIT \
    ARROW_TARBALL_SHA256 \
    ROCKSDB_COMMIT \
    ROCKSDB_TARBALL_SHA256 \
    LIBRDKAFKA_COMMIT \
    LIBRDKAFKA_TARBALL_SHA256 \
    MILVUS_LOOPBACK_PATCH_SHA256; do
    if [[ -z "${!variable:-}" ]]; then
      echo "missing required build input: ${variable}" >&2
      exit 64
    fi
  done

  [[ "${MILVUS_VERSION}" == "2.6.15" ]]
  for variable in \
    MILVUS_SOURCE_COMMIT \
    MILVUS_STORAGE_COMMIT \
    MILVUS_COMMON_COMMIT \
    ARROW_COMMIT \
    ROCKSDB_COMMIT \
    LIBRDKAFKA_COMMIT; do
    [[ "${!variable}" =~ ^[0-9a-f]{40}$ ]]
  done
  for variable in \
    MILVUS_DEB_SHA256 \
    MILVUS_SOURCE_TARBALL_SHA256 \
    MILVUS_STORAGE_TARBALL_SHA256 \
    MILVUS_COMMON_TARBALL_SHA256 \
    ARROW_TARBALL_SHA256 \
    ROCKSDB_TARBALL_SHA256 \
    LIBRDKAFKA_TARBALL_SHA256 \
    MILVUS_LOOPBACK_PATCH_SHA256; do
    [[ "${!variable}" =~ ^[0-9a-f]{64}$ ]]
  done
}

fetch_archive() {
  local url="$1"
  local expected_sha256="$2"
  local destination="$3"
  local archive
  archive="$(mktemp /tmp/milvus-relink-archive.XXXXXX.tar.gz)"
  curl --fail --location --retry 5 --output "${archive}" "${url}"
  echo "${expected_sha256}  ${archive}" | sha256sum --check --strict
  mkdir -p "${destination}"
  tar --extract --gzip --strip-components=1 \
    --file "${archive}" --directory "${destination}"
  rm -f -- "${archive}"
}

prepare_sources() {
  require_exact_inputs
  mkdir -p \
    "${RELINK_ROOT}/deps" \
    "${RELINK_ROOT}/include/librdkafka" \
    "${RELINK_ROOT}/out"

  local deb
  deb="$(mktemp /tmp/milvus-relink.XXXXXX.deb)"
  curl --fail --location --retry 5 \
    --output "${deb}" \
    "https://github.com/milvus-io/milvus/releases/download/v${MILVUS_VERSION}/milvus_${MILVUS_VERSION}-1_amd64.deb"
  echo "${MILVUS_DEB_SHA256}  ${deb}" | sha256sum --check --strict
  mkdir -p "${MILVUS_ROOT}"
  dpkg-deb --extract "${deb}" "${MILVUS_ROOT}"
  rm -f -- "${deb}"

  fetch_archive \
    "https://codeload.github.com/milvus-io/milvus/tar.gz/${MILVUS_SOURCE_COMMIT}" \
    "${MILVUS_SOURCE_TARBALL_SHA256}" \
    "${SOURCE_ROOT}"
  fetch_archive \
    "https://codeload.github.com/milvus-io/milvus-storage/tar.gz/${MILVUS_STORAGE_COMMIT}" \
    "${MILVUS_STORAGE_TARBALL_SHA256}" \
    "${RELINK_ROOT}/deps/milvus-storage"
  fetch_archive \
    "https://codeload.github.com/zilliztech/milvus-common/tar.gz/${MILVUS_COMMON_COMMIT}" \
    "${MILVUS_COMMON_TARBALL_SHA256}" \
    "${RELINK_ROOT}/deps/milvus-common"
  fetch_archive \
    "https://codeload.github.com/apache/arrow/tar.gz/${ARROW_COMMIT}" \
    "${ARROW_TARBALL_SHA256}" \
    "${RELINK_ROOT}/deps/arrow"
  fetch_archive \
    "https://codeload.github.com/facebook/rocksdb/tar.gz/${ROCKSDB_COMMIT}" \
    "${ROCKSDB_TARBALL_SHA256}" \
    "${RELINK_ROOT}/deps/rocksdb"
  fetch_archive \
    "https://codeload.github.com/confluentinc/librdkafka/tar.gz/${LIBRDKAFKA_COMMIT}" \
    "${LIBRDKAFKA_TARBALL_SHA256}" \
    "${RELINK_ROOT}/deps/librdkafka"

  install -m 0644 \
    "${RELINK_ROOT}/deps/librdkafka/src/rdkafka.h" \
    "${RELINK_ROOT}/include/librdkafka/rdkafka.h"
  install -m 0644 \
    "${RELINK_ROOT}/deps/librdkafka/src/rdkafka_mock.h" \
    "${RELINK_ROOT}/include/librdkafka/rdkafka_mock.h"

  test -f "${SOURCE_ROOT}/internal/core/src/common/type_c.h"
  test -f "${RELINK_ROOT}/deps/milvus-common/include/common/common_type_c.h"
  test -f "${RELINK_ROOT}/deps/milvus-storage/cpp/include/milvus-storage/ffi_c.h"
  test -f "${RELINK_ROOT}/deps/arrow/cpp/src/arrow/c/abi.h"
  test -f "${RELINK_ROOT}/deps/arrow/cpp/src/arrow/c/helpers.h"
  test -f "${RELINK_ROOT}/deps/rocksdb/include/rocksdb/c.h"
  test -f "${RELINK_ROOT}/include/librdkafka/rdkafka.h"
  test -x "${MILVUS_ROOT}/usr/bin/milvus"
  test -f "${MILVUS_LIB}/libmilvus_core.so"
  test -f "${MILVUS_LIB}/libmilvus-storage.so"
}

apply_loopback_patch() {
  require_exact_inputs
  echo "${MILVUS_LOOPBACK_PATCH_SHA256}  ${PATCH_PATH}" \
    | sha256sum --check --strict
  test "$(
    sha256sum "${SOURCE_ROOT}/pkg/util/netutil/listener.go" | awk '{print $1}'
  )" = "33806197d30eba492e45e69948864df9b8c6db4c94d2e9645ca0fa883f96e1aa"
  test "$(
    sha256sum "${SOURCE_ROOT}/pkg/util/netutil/listener_test.go" | awk '{print $1}'
  )" = "2fa464502270cc033e50132f4b36fad096e872d32c5bf2fbe816a21143b4692c"
  test "$(
    sha256sum "${SOURCE_ROOT}/internal/http/server.go" | awk '{print $1}'
  )" = "34449fc46eec93d6e6bd525cf1249658a33f2d4ac8daeb7c1c01413d97368706"
  test "$(
    sha256sum "${SOURCE_ROOT}/internal/http/server_test.go" | awk '{print $1}'
  )" = "f5bbee53cd05da16616e389f357b50c0c26a3f8ba99b432425e5f918f6544e56"

  git -C "${SOURCE_ROOT}" apply --check "${PATCH_PATH}"
  git -C "${SOURCE_ROOT}" apply "${PATCH_PATH}"
  test "$(
    grep --count 'net.JoinHostPort(config.ip' \
      "${SOURCE_ROOT}/pkg/util/netutil/listener.go"
  )" = "4"
  grep --fixed-strings \
    'DefaultListenHost = "127.0.0.1"' \
    "${SOURCE_ROOT}/internal/http/server.go"
  if [[ -n "$(
    gofmt -d \
      "${SOURCE_ROOT}/pkg/util/netutil/listener.go" \
      "${SOURCE_ROOT}/pkg/util/netutil/listener_test.go" \
      "${SOURCE_ROOT}/internal/http/server.go" \
      "${SOURCE_ROOT}/internal/http/server_test.go"
  )" ]]; then
    echo "Milvus loopback patch is not gofmt-clean" >&2
    exit 65
  fi
}

build_frontend() {
  require_exact_inputs
  test "$(go version)" = "go version go1.25.8 linux/amd64"
  test "$(uname -m)" = "x86_64"

  export CGO_ENABLED=1
  export GO111MODULE=on
  export GOAMD64=v1
  export GOFLAGS=-buildvcs=false
  export GOTOOLCHAIN=local
  export LD_LIBRARY_PATH="${MILVUS_LIB}"
  export PKG_CONFIG_PATH="${RELINK_ROOT}/pkgconfig"

  mapfile -t package_versions < <(
    pkg-config --modversion \
      milvus_core milvus-storage rocksdb rdkafka jemalloc
  )
  test "${package_versions[*]}" = "2.6.15 2.6.15 6.29.5 1.9.1 5.2.1"

  (
    cd "${SOURCE_ROOT}/pkg"
    go mod download
    go mod verify
    go test -mod=readonly -count=1 ./util/netutil
  )
  (
    cd "${SOURCE_ROOT}"
    go mod download
    go mod verify
    mkdir -p "${RELINK_ROOT}/http-test-data"
    MILVUSCONF="${SOURCE_ROOT}/configs" \
      ETCD_USE_EMBED=false \
      LOCAL_STORAGE_PATH="${RELINK_ROOT}/http-test-data" \
      go test -mod=readonly -count=1 ./internal/http
  )

  local ldflags
  ldflags="-s -w -buildid= -r ${MILVUS_LIB}"
  ldflags+=" -X 'github.com/milvus-io/milvus/cmd/milvus.BuildTags=pkg/v${MILVUS_VERSION}+s2cs-loopback1'"
  ldflags+=" -X 'github.com/milvus-io/milvus/cmd/milvus.BuildTime=Tue Apr 28 12:07:28 UTC 2026'"
  ldflags+=" -X 'github.com/milvus-io/milvus/cmd/milvus.GitCommit=${MILVUS_SOURCE_COMMIT:0:10}'"
  ldflags+=" -X 'github.com/milvus-io/milvus/cmd/milvus.GoVersion=$(go version)'"
  ldflags+=" -X 'github.com/milvus-io/milvus/cmd/milvus.MilvusVersion=${MILVUS_VERSION}'"

  local output
  for output in milvus.first milvus.second; do
    (
      cd "${SOURCE_ROOT}"
      CGO_LDFLAGS="-Wl,-rpath,${MILVUS_LIB}" \
        go build \
          -mod=readonly \
          -buildvcs=false \
          -trimpath \
          -pgo="${SOURCE_ROOT}/configs/pgo/default.pgo" \
          -tags=dynamic,sonic,with_jemalloc \
          -ldflags="${ldflags}" \
          -o "${RELINK_ROOT}/out/${output}" \
          ./cmd/main.go
    )
  done
  cmp --silent \
    "${RELINK_ROOT}/out/milvus.first" \
    "${RELINK_ROOT}/out/milvus.second"
  install -m 0755 \
    "${RELINK_ROOT}/out/milvus.first" \
    "${RELINK_ROOT}/out/milvus"

  go version "${RELINK_ROOT}/out/milvus" | grep --fixed-strings "go1.25.8"
  go version -m "${RELINK_ROOT}/out/milvus" \
    | grep --fixed-strings -- "-tags=dynamic,sonic,with_jemalloc"
  go version -m "${RELINK_ROOT}/out/milvus" \
    | grep --fixed-strings "CGO_ENABLED=1"
  go version -m "${RELINK_ROOT}/out/milvus" \
    | grep --fixed-strings "GOAMD64=v1"

  local runpath
  runpath="$(
    readelf -d "${RELINK_ROOT}/out/milvus" |
      sed -n 's/.*Library runpath: \[\(.*\)\]/\1/p'
  )"
  test "${runpath}" = "${MILVUS_LIB}"
  for soname in \
    libmilvus-storage.so \
    libmilvus_core.so \
    librdkafka.so.1 \
    librocksdb.so.6 \
    libjemalloc.so.2; do
    readelf -d "${RELINK_ROOT}/out/milvus" \
      | grep --fixed-strings "Shared library: [${soname}]"
  done
  local ldd_output
  if ! ldd_output="$(ldd "${RELINK_ROOT}/out/milvus" 2>&1)"; then
    printf '%s\n' "${ldd_output}" >&2
    exit 66
  fi
  if grep --fixed-strings "not found" <<<"${ldd_output}"; then
    exit 66
  fi
  local ldd_relocations
  if ! ldd_relocations="$(ldd -r "${RELINK_ROOT}/out/milvus" 2>&1)"; then
    printf '%s\n' "${ldd_relocations}" >&2
    exit 66
  fi
  if grep -E "undefined symbol|not found" <<<"${ldd_relocations}"; then
    exit 66
  fi
  if readelf -d "${RELINK_ROOT}/out/milvus" \
    | grep -E "/src|/tmp|/opt/milvus-relink"; then
    exit 66
  fi

  mkdir -p "${RELINK_ROOT}/smoke-data"
  (
    cd "${MILVUS_ROOT}/etc/milvus"
    ETCD_USE_EMBED=false \
      LOCAL_STORAGE_PATH="${RELINK_ROOT}/smoke-data" \
      timeout 20s "${RELINK_ROOT}/out/milvus" dry-run
    ETCD_USE_EMBED=false \
      LOCAL_STORAGE_PATH="${RELINK_ROOT}/smoke-data" \
      timeout 20s "${RELINK_ROOT}/out/milvus" run standalone -h
  )
}

if [[ "$#" -ne 1 ]]; then
  echo "usage: $0 prepare|patch|build" >&2
  exit 64
fi

case "$1" in
  prepare)
    prepare_sources
    ;;
  patch)
    apply_loopback_patch
    ;;
  build)
    build_frontend
    ;;
  *)
    echo "unknown command: $1" >&2
    exit 64
    ;;
esac

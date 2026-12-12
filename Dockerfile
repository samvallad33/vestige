# Multi-arch Dockerfile for running the Vestige MCP server in an isolated container.
#
# Installs prebuilt native Linux Rust binaries directly from verified GitHub Release
# archives (with SHA-256 verification) onto Debian Bookworm (glibc 2.36 >= 2.34).
# Stamps the Official MCP Registry OCI ownership annotation.

FROM debian:bookworm-slim

ARG VESTIGE_VERSION=7.2.1
ARG TARGETARCH

LABEL io.modelcontextprotocol.server.name="io.github.samvallad33/vestige" \
      org.opencontainers.image.title="Vestige" \
      org.opencontainers.image.description="Local Rust safety kernel, signed audit log, and deterministic memory for AI coding agents." \
      org.opencontainers.image.source="https://github.com/samvallad33/vestige" \
      org.opencontainers.image.version="${VESTIGE_VERSION}" \
      org.opencontainers.image.licenses="AGPL-3.0-only"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN set -eu; \
    case "${TARGETARCH}" in \
      amd64|"") TARGET="x86_64-unknown-linux-gnu" ;; \
      arm64) TARGET="aarch64-unknown-linux-gnu" ;; \
      *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    ARCHIVE="vestige-mcp-${TARGET}.tar.gz"; \
    BASE="https://github.com/samvallad33/vestige/releases/download/v${VESTIGE_VERSION}/${ARCHIVE}"; \
    TMPDIR="$(mktemp -d)"; \
    curl -fsSL "${BASE}" -o "${TMPDIR}/${ARCHIVE}"; \
    curl -fsSL "${BASE}.sha256" -o "${TMPDIR}/${ARCHIVE}.sha256"; \
    (cd "${TMPDIR}" && sha256sum -c "${ARCHIVE}.sha256"); \
    tar -xzf "${TMPDIR}/${ARCHIVE}" -C "${TMPDIR}"; \
    for bin in vestige-mcp vestige vestige-hook vestige-restore vestige-upgrade; do \
      install -m 755 "${TMPDIR}/${bin}" "/usr/local/bin/${bin}"; \
    done; \
    rm -rf "${TMPDIR}"; \
    vestige-mcp --version

ENV VESTIGE_DATA_DIR=/data
RUN mkdir -p /data

ENTRYPOINT ["vestige-mcp"]

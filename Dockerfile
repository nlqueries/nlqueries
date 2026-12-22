# syntax=docker/dockerfile:1
# Pinned by DIGEST, not by tag. A tag is mutable: `python:3.11-slim` is a
# different set of bytes this week than last, so "the same Dockerfile" would not
# mean the same image, and a rebuild could pick up a base nobody reviewed. The
# tag is kept beside the digest because a digest alone is unreadable — the tag
# says what it is, the digest says which one.
#
# This is the MULTI-ARCH INDEX digest, so pinning does not foreclose a
# multi-arch build. To update, deliberately:
#   docker buildx imagetools inspect python:3.11-slim-bookworm
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39

# No system packages are added to the base image. Nothing at runtime needs
# curl: the healthcheck below is Python, which the image already carries, and
# an HTTP client left in a server image is only something else to patch.
#
# Packages the base already has are upgraded when Debian has published a
# security release the newest base digest does not carry yet. Each is named
# with its exact version, so a rebuild installs the same bytes the way the
# digest and the lock do; --only-upgrade means apt adds nothing: a name the
# base does not have is skipped.
#
# They come from snapshot.debian.org's copy of bookworm-security at a fixed
# time, and from nowhere else: the live archive keeps only the newest
# security release of a package, so a pinned version would vanish from it,
# and the image build would fail, the day Debian publishes the next one.
# A snapshot keeps every version it ever served. check-valid-until=no is
# needed because a snapshot's Release file is past its expiry date by
# design; apt still checks its signature against the base's Debian keyring.
#
# The build fails once a base carrying a newer version is taken (apt does not
# downgrade): drop that package, or the whole step once the base carries
# every fix. To add a fix, take a snapshot that carries it. Currently: zlib1g
# (CVE-2026-85091), libzstd1 (CVE-2026-124851) and the four PAM packages
# (CVE-2025-6020).
RUN echo "deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261201T194039Z bookworm-security main" \
      > /tmp/snapshot.list \
 && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/nonexistent update \
 && apt-get -o Dir::Etc::SourceList=/tmp/snapshot.list -o Dir::Etc::SourceParts=/nonexistent \
      install --yes --no-install-recommends --only-upgrade \
      zlib1g=1:1.2.13.dfsg-1+deb12u1 \
      libzstd1=1.5.4+dfsg2-5+deb12u1 \
      libpam0g=1.5.2-6+deb12u3 \
      libpam-runtime=1.5.2-6+deb12u3 \
      libpam-modules=1.5.2-6+deb12u3 \
      libpam-modules-bin=1.5.2-6+deb12u3 \
 && rm -rf /var/lib/apt/lists/* /tmp/snapshot.list

WORKDIR /app

# Redirect home-dir paths to a container-friendly location.
# These can all be overridden at runtime via env vars or a mounted volume.
# NLQ_STATE_DIR covers what the four below do not -- the CLI's session
# files and the embedding daemon's pid file -- which otherwise land in
# ~/.nlqueries, on the read-only root filesystem compose runs the image with.
ENV NLQ_STATE_DIR=/data/nlqueries \
    KB_PATH=/data/nlqueries/knowledge_base \
    CONNECTORS_FILE=/data/nlqueries/connectors.yaml \
    CAPSULES_DIR=/data/nlqueries/capsules \
    FEEDBACK_DIR=/data/nlqueries/feedback

# A non-root account that owns only what it needs to write. Root in a
# container is not a host compromise on its own, but it removes a layer for
# free, and every other image in this project already does it.
RUN useradd --system --create-home --uid 10001 nlqueries \
 && mkdir -p /data/nlqueries \
 && chown -R nlqueries:nlqueries /data/nlqueries

# ── dependency layer (re-runs only when pyproject.toml changes) ───────────────
# Installed from a committed, fully-hashed lock rather than resolved here, so a
# rebuild of the same commit installs the same bytes and a yanked or compromised
# upstream release cannot be adopted silently (SEC-11). Regenerate with
# scripts/lock-deps.sh; see docs/dependency-locking.md.
#
# pip is pinned too: the tool doing the verifying should not be the one thing
# left floating.
COPY requirements/core.lock ./requirements/
RUN pip install --no-cache-dir "pip==26.2" \
 && pip install --no-cache-dir --require-hashes -r requirements/core.lock

# The package itself. --no-deps because the closure above already satisfies it;
# stub the source so hatchling can build the metadata without the full tree.
#
# pip goes once this is installed. The application never runs it, and it
# carries its own copies of certifi, urllib3, msgpack and setuptools, which
# nothing else loads and which lag the lock's: the image scan reports each of
# their advisories against the image, and no pip release has yet caught up
# with all four. An image built on this one that needs pip gets it back with
# `python -m ensurepip`, which installs the pip 24.0 the base image bundles;
# upgrade it before installing anything.
COPY pyproject.toml LICENSE README.md ./
RUN mkdir -p nlqueries && touch nlqueries/__init__.py \
 && pip install --no-cache-dir --no-deps -e . \
 && rm -rf nlqueries \
 && python -m pip uninstall --yes pip

# No compiled kernels from the Hugging Face Hub at runtime. From 5.25.0
# transformers turns `kernels` on whenever it loads a model. On a GPU (cuda,
# rocm or xpu) that replaces layers such as GELU, which the embedding model has,
# with a compiled kernel downloaded from the Hub: native code that
# requirements/core.lock does not hash. On a CPU it downloads nothing. With this
# set every device runs torch's own layers, as before 5.25.0.
ENV USE_HUB_KERNELS=NO

# ── application source ────────────────────────────────────────────────────────
COPY nlqueries/ ./nlqueries/

# The image exposes a port, so it serves one. `main()` defaults to stdio, which
# is right for Claude Desktop and useless in a detached container.
#
# Binding 0.0.0.0 here is the container's own interface, not the host's — what
# makes it safe is the host publishing it on loopback, which is a decision only
# the operator can make. So the image does NOT set NLQ_ALLOW_INSECURE_BIND: it
# refuses to start with a message explaining the exposure, and compose sets the
# variable deliberately. An image that carried its own bypass would mean every
# `docker run` silently opted in.
ENV MCP_TRANSPORT=sse \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8080

EXPOSE 8080

# A TCP connect, not an HTTP GET. `health` is an MCP tool, not a route — the
# old probe curled /health and would have 404'd on a healthy server. There is no
# cheap HTTP endpoint to hit here, and asking the SSE path would open a stream
# that never closes, so "is anything accepting connections on the port" is the
# honest question. Python, because it is already in the image.
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import socket,os,sys; s=socket.create_connection(('127.0.0.1', int(os.getenv('MCP_PORT','8080'))), 3); s.close()" || exit 1

USER nlqueries

CMD ["python", "-m", "nlqueries.mcp_server"]

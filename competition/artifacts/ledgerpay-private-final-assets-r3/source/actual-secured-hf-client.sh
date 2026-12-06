#!/usr/bin/env bash
set -euo pipefail
docker run --rm \
  -e HF_TOKEN -e GH_TOKEN \
  -e OPENROUTER_API_KEY -e WHITECIRCLE_API_KEY -e MODAL_CREDIT_CODE \
  -e MODAL_TOKEN_ID -e MODAL_TOKEN_SECRET \
  -e HTTP_PROXY -e HTTPS_PROXY -e ALL_PROXY -e NO_PROXY \
  -e SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
  -e PYTHONPATH=/sdk -e PYTHONDONTWRITEBYTECODE=1 \
  -v /etc/ssl/certs/ca-certificates.crt:/etc/ssl/certs/ca-certificates.crt:ro \
  -v /tmp/halo-hf-client-133:/sdk:ro \
  -v /etc/ssl/certs/ca-certificates.crt:/sdk/certifi/cacert.pem:ro \
  -v /workspace/ledgerpay-private-hf-tools:/tools:ro \
  -v /workspace/halo-private:/workspace:ro \
  -v /tmp:/local \
  -w /workspace python:3.12-slim "$@"

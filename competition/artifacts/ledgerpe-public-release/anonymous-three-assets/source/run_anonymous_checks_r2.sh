#!/usr/bin/env bash
set -euo pipefail
# Exec the stdlib-only verifier with an exact environment allowlist and empty HOME.
# No dependency install, credential variable, Hub cache or system Python package is used.
exec python3 -I -B -c \
  'import os,sys; keep=("PATH","LANG","LC_ALL","TZ","HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","NO_PROXY","http_proxy","https_proxy","all_proxy","no_proxy"); env={k:os.environ[k] for k in keep if k in os.environ}; env.update(HOME="/tmp/ledgerpay-anonymous-empty-home",SSL_CERT_FILE="/etc/ssl/certs/ca-certificates.crt",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1",PYTHONDONTWRITEBYTECODE="1"); os.makedirs(env["HOME"],exist_ok=True); assert not os.listdir(env["HOME"]); os.execve(sys.executable,[sys.executable,"-I","-B","/workspace/ledgerpay-public-verification-tools/verify_anonymous_release_r2.py",*sys.argv[1:]],env)' "$@"

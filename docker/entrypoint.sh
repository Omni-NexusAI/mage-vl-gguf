#!/bin/sh
set -eu

if [ "$(id -u)" -eq 0 ]; then
    mkdir -p /cache/xdg
    chown -R llama:llama /cache
    exec setpriv --reuid=llama --regid=llama --keep-groups \
        python3 -m uvicorn mage_gateway:app --app-dir /opt/mage --host 0.0.0.0 --port 8080
fi

exec python3 -m uvicorn mage_gateway:app --app-dir /opt/mage --host 0.0.0.0 --port 8080

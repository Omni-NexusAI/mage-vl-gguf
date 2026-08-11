#!/bin/sh
set -eu
exec python3 -m uvicorn mage_gateway:app --app-dir /opt/mage --host 0.0.0.0 --port 8080

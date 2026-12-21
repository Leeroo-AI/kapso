#!/bin/bash
# Stop local wiki (keeps data in Docker volumes)
# Usage: ./stop.sh

set -euo pipefail
cd "$(dirname "$0")"

# Compose resolves the file's variables for every command, and this one
# needs none of the secrets: any value satisfies it here.
for name in DB_ROOT_PASSWORD MW_DB_PASSWORD WIKI_ADMIN_PASSWORD WIKI_AGENT_PASSWORD WIKI_REFRESH_TOKEN; do
    export "${name}=${!name:-unused}"
done

echo "Stopping wiki..."
docker compose down

echo ""
echo "Wiki stopped."
echo "   Data is preserved in Docker volume."
echo "   Run ./start.sh to restart."


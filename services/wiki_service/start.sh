#!/bin/bash
# Start wiki service - builds image and brings up containers
# Usage: ./start.sh [--wiki-dir PATH] [--port PORT] [--fresh]
#
# Options:
#   --wiki-dir PATH   Path to wiki data directory (relative to project root)
#                     Default: data/wikis
#   --port PORT       Starting port number (will auto-increment if in use)
#                     Default: 8080
#   --fresh           Force reimport of wiki pages (removes import flag)
#
# Examples:
#   ./start.sh                                    # Uses data/wikis on port 8080
#   ./start.sh --wiki-dir data/wikis_llm_finetuning
#   ./start.sh --wiki-dir data/wikis_llm_finetuning --fresh
#   ./start.sh --port 8090

set -euo pipefail
cd "$(dirname "$0")"

# Function to check if a port is available
is_port_available() {
    local port=$1
    # Check if anything is listening on the port
    if command -v ss &> /dev/null; then
        ! ss -tuln | grep -q ":${port} "
    elif command -v netstat &> /dev/null; then
        ! netstat -tuln | grep -q ":${port} "
    else
        # Fallback: try to connect and see if it fails
        ! (echo >/dev/tcp/localhost/$port) 2>/dev/null
    fi
}

# Function to find an available port starting from a given port
find_available_port() {
    local start_port=$1
    local max_tries=${2:-10}
    local port=$start_port

    for ((i=0; i<max_tries; i++)); do
        if is_port_available $port; then
            echo $port
            return 0
        fi
        echo "Warning: Port $port is in use, trying next..." >&2
        port=$((port + 1))
    done

    echo "Error: Could not find available port after $max_tries attempts" >&2
    return 1
}

# Parse command line arguments
WIKI_DIR_ARG=""
PORT_ARG=""
FRESH_IMPORT=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --wiki-dir)
            WIKI_DIR_ARG="$2"
            shift 2
            ;;
        --port)
            PORT_ARG="$2"
            shift 2
            ;;
        --fresh)
            FRESH_IMPORT=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./start.sh [--wiki-dir PATH] [--port PORT] [--fresh]"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "  Wiki Service"
echo "=========================================="
echo ""

# Create .env from the template if missing
if [ ! -f .env ]; then
    echo "Creating .env from .env.example..."
    cp .env.example .env
fi

# Source env for the port variable and the secrets
set -a
source .env 2>/dev/null || true
set +a

# The passwords and the stats-refresh token live in .env and have no built-in
# values. A new wiki gets random ones here, once. An installed wiki (config/
# holds its LocalSettings.php) keeps the passwords it was installed with, so a
# missing one is reported, not generated. The token is shared only by the
# running containers, so it can always be generated.
new_secret() {
    head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n'
}
generated=""
for name in DB_ROOT_PASSWORD MW_DB_PASSWORD WIKI_ADMIN_PASSWORD WIKI_AGENT_PASSWORD WIKI_REFRESH_TOKEN; do
    if [ -n "${!name:-}" ]; then
        continue
    fi
    if [ "$name" != "WIKI_REFRESH_TOKEN" ] && [ -f config/LocalSettings.php ]; then
        echo "Error: $name is not set in .env."
        echo "This wiki is already installed, so set it to the password it was installed with,"
        echo "or run ./reset.sh to start again from an empty wiki."
        exit 1
    fi
    value="$(new_secret)"
    # Start on a new line even when .env does not end with one
    if [ -s .env ] && [ -n "$(tail -c 1 .env)" ]; then
        echo "" >> .env
    fi
    echo "${name}=${value}" >> .env
    export "${name}=${value}"
    generated="${generated} ${name}"
done
if [ -n "$generated" ]; then
    chmod 600 .env
    echo "Generated in .env:${generated}"
fi

# Determine starting port (command line arg > env var > default)
if [ -n "$PORT_ARG" ]; then
    START_PORT="$PORT_ARG"
else
    START_PORT="${WIKI_PORT:-8080}"
fi

# Find an available port
echo "Checking port availability..."
PORT=$(find_available_port $START_PORT)
if [ $? -ne 0 ]; then
    echo "Error: Failed to find an available port"
    exit 1
fi

# Export the port for docker-compose
export WIKI_PORT="$PORT"
echo "Using wiki port: $PORT"

# Set wiki directory (command line arg > env var > default)
if [ -n "$WIKI_DIR_ARG" ]; then
    export WIKI_DIR="$WIKI_DIR_ARG"
elif [ -z "${WIKI_DIR:-}" ]; then
    export WIKI_DIR="data/wikis"
fi

echo "Wiki data directory: $WIKI_DIR"

# Docker Desktop on macOS does not pass inotify events from the host into
# containers, so the sync would never see local file edits. Poll there
# unless SYNC_WATCH_MODE is already set (e.g. in .env).
if [ -z "${SYNC_WATCH_MODE:-}" ] && [ "$(uname -s)" = "Darwin" ]; then
    export SYNC_WATCH_MODE=polling
fi
echo "Sync watch mode: ${SYNC_WATCH_MODE:-events}"

# Remove import flag if --fresh specified (forces reimport)
if [ "$FRESH_IMPORT" = true ]; then
    IMPORT_FLAG="../../${WIKI_DIR}/.wikis_imported"
    if [ -f "$IMPORT_FLAG" ]; then
        echo "Removing import flag for fresh import..."
        rm -f "$IMPORT_FLAG"
    fi
fi

# Create directories for volumes (config holds the persisted LocalSettings.php)
mkdir -p images state outbox config

# Build the wiki and sync images
echo ""
echo "Building images..."
docker compose build wiki wiki-sync

# Start containers
echo "Starting containers..."
docker compose up -d

# Wait for wiki to be healthy
echo ""
echo "Waiting for wiki to be ready..."
echo "   (This may take 1-2 minutes on first run)"
echo ""

tries=90
while ((tries--)); do
    # Check if wiki responds with HTTP 200 or 301/302
    if curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PORT}" | grep -qE "^(200|301|302)$"; then
        echo ""
        echo "Wiki server is up, running page import..."
        echo ""
        
        # Run wiki import inside the container in background and poll for completion
        # This avoids SIGPIPE issues with long-running docker exec commands
        docker compose exec -d wiki bash -c '/import_wikis.sh > /tmp/import_output.log 2>&1; echo $? > /tmp/import_done'
        
        # Wait for import to complete (check for marker file)
        # Show ALL new lines since last check so no imported pages are skipped
        # No timeout — waits until import finishes regardless of page count
        lines_shown=0
        while true; do
            if docker compose exec -T wiki test -f /tmp/import_done 2>/dev/null; then
                # Import done — show any remaining lines we haven't printed yet
                docker compose exec -T wiki tail -n +$((lines_shown + 1)) /tmp/import_output.log 2>/dev/null || true
                break
            fi
            # Show all new lines since last check
            new_output=$(docker compose exec -T wiki tail -n +$((lines_shown + 1)) /tmp/import_output.log 2>/dev/null || echo "")
            if [[ -n "$new_output" ]]; then
                echo "$new_output"
                # Count how many lines we've now shown
                new_count=$(echo "$new_output" | wc -l)
                lines_shown=$((lines_shown + new_count))
            fi
            sleep 1
        done
        
        # Get exit code and show final output
        import_exit_code=$(docker compose exec -T wiki cat /tmp/import_done 2>/dev/null | tr -d '[:space:]')
        echo ""
        docker compose exec -T wiki tail -5 /tmp/import_output.log 2>/dev/null || true
        
        echo ""
        if [ "$import_exit_code" = "0" ]; then
            echo "Page import completed successfully."
        else
            echo "Warning: Page import exited with code $import_exit_code"
            echo "Check logs with: docker compose exec wiki cat /tmp/import_output.log"
        fi
        
        echo ""
        echo "=========================================="
        echo "Wiki is ready!"
        echo ""
        echo "   URL:      http://localhost:${PORT}"
        echo ""
        echo "   Admin:    ${MW_ADMIN_USER:-admin}"
        echo "   API User: ${MW_AGENT_USER:-agent}"
        echo "   Passwords are in .env (WIKI_ADMIN_PASSWORD, WIKI_AGENT_PASSWORD)"
        echo ""
        echo "   Sync:     Bidirectional sync enabled"
        echo "             Local files <-> Wiki pages"
        echo "             Watch mode: ${SYNC_WATCH_MODE:-events}"
        echo "=========================================="
        echo ""

        echo ""
        echo "Commands:"
        echo "  ./stop.sh   - Stop wiki (keeps data)"
        echo "  ./reset.sh  - Delete all data"
        echo "  docker compose logs -f wiki      - View wiki logs"
        echo "  docker compose logs -f wiki-sync - View sync logs"
        echo ""
        exit 0
    fi
    printf "."
    sleep 2
done

echo ""
echo "Error: Wiki did not start in time."
echo ""
echo "Check logs with: docker compose logs wiki"
exit 1

# Wiki Service

A MediaWiki stack for serving and displaying wiki files from `data/wikis/`.

A self-contained MediaWiki stack with Semantic MediaWiki, PageForms, Cargo, and more.
Run a full wiki locally with a single command. **Automatically imports wiki pages from 
`data/wikis/` on startup and supports two-way sync.**

## Quick Start

```bash
# 1. Start the wiki (auto-imports pages from data/wikis/)
#    A first run copies .env.example to .env and writes random passwords into it
./start.sh

# 2. Access at http://localhost:8080
#    Login: admin, with WIKI_ADMIN_PASSWORD from .env
```

To choose your own passwords, copy `.env.example` to `.env` and set them
before the first start. The commands below read them from `.env`; load it
into your shell first with `set -a; source .env; set +a`.

## Two-Way Sync with data/wikis

The wiki service automatically syncs with `data/wikis/`:

### Import (Automatic on Startup)

When the wiki starts, it automatically imports all `.mediawiki` files from `data/wikis/`:
- Files are organized by repository: `data/wikis/{repo_name}/{Page_Name}.mediawiki`
- Pages are created with titles: `{repo_name}/{Page_Name}`
- Import only runs once (flag file tracks completion)

To force reimport:
```bash
# Set FORCE_REIMPORT=true in .env or run:
docker compose exec wiki bash -c "FORCE_REIMPORT=true /import_wikis.sh"
```

### Export (On Demand)

To sync edits made in the wiki back to `data/wikis/`:

```bash
# Export all pages
python3 tools/export_wikis.py \
  --base http://localhost:8080 \
  --user agent \
  --password "$WIKI_AGENT_PASSWORD" \
  --output ../../data/wikis

# Export specific repository only
python3 tools/export_wikis.py \
  --base http://localhost:8080 \
  --user agent \
  --password "$WIKI_AGENT_PASSWORD" \
  --output ../../data/wikis \
  --prefix huggingface_text-generation-inference

# Dry run (see what would be exported)
python3 tools/export_wikis.py \
  --base http://localhost:8080 \
  --output ../../data/wikis \
  --dry-run
```

## Commands

| Command | Description |
|---------|-------------|
| `./start.sh` | Build and start wiki |
| `./stop.sh` | Stop wiki (keeps data) |
| `./reset.sh` | Stop and delete all data |
| `docker compose logs -f wiki` | View wiki logs |
| `docker compose logs -f db` | View database logs |

## Configuration

Edit `.env` to customize:

```ini
WIKI_PORT=8080            # Access port
WIKI_BIND=127.0.0.1       # Address the port is published on
MW_SITENAME="Local Wiki"  # Wiki name
MW_ADMIN_USER=admin       # Admin username
SYNC_WATCH_MODE=events    # How sync notices local edits: events or polling
```

The port is published on `127.0.0.1`, so the wiki is reached from this
machine, directly or through a proxy running on it. Set `WIKI_BIND=0.0.0.0`
to publish it on every interface.

`.env.example` lists every setting. The passwords (`DB_ROOT_PASSWORD`,
`MW_DB_PASSWORD`, `WIKI_ADMIN_PASSWORD`, `WIKI_AGENT_PASSWORD`) and
`WIKI_REFRESH_TOKEN`, the token the sync service sends to
`refresh-stats.php`, have no defaults. `./start.sh` generates them for a new
wiki. The database and the admin account keep the password they were created
with, so for a wiki that is already installed `./start.sh` asks for a missing
password instead of generating one.

`SYNC_WATCH_MODE` defaults to `events` (inotify). Docker Desktop on macOS
does not pass inotify events from the Mac into containers, so `start.sh`
switches to `polling` there unless you set the variable yourself. Polling
rescans `data/wikis/` every second. If you start the stack with
`docker compose up` on a Mac, set `SYNC_WATCH_MODE=polling` in `.env`.

## Test API Access

Use the included Python client:

```bash
python3 tools/mw_client.py \
  --base http://localhost:8080 \
  --user agent \
  --password "$WIKI_AGENT_PASSWORD" \
  --prefix Sandbox:Test
```

Expected output:
```
✔ login ok (API: http://localhost:8080/api.php)
✔ create Sandbox:Test_...
✔ append to Sandbox:Test_...
✔ move Sandbox:Test_... → Sandbox:Test_..._Moved
✔ delete Sandbox:Test_..._Moved
🎉 All API operations succeeded.
```

## Run Indexer (optional)

The indexer pulls recent changes for incremental indexing:

```bash
WIKI_URL=http://localhost:8080 \
MW_USER=agent \
MW_PASS="$WIKI_AGENT_PASSWORD" \
RC_STATE=./state/index_state.json \
OUTBOX_FILE=./outbox/latest.ndjson \
python3 tools/recentchanges_pull.py
```

## Included Extensions

| Extension | Purpose |
|-----------|---------|
| Semantic MediaWiki | Structured data and queries |
| PageForms | Form-based page editing |
| Cargo | Database-like tables |
| VisualEditor | WYSIWYG editing |
| SyntaxHighlight | Code highlighting |
| Math | LaTeX math rendering |
| Mermaid | Diagrams (flowcharts, sequence, etc.) |
| DynamicPageList3 | Dynamic page listings |
| Network | Interactive page relationship graphs |

## Knowledge Graph Visualization

The **Network extension** provides interactive graph visualization of page relationships.
Click any node to navigate to that page.

### Usage

Add this to any wiki page to show its link network:

```wikitext
{{#network:{{FULLPAGENAME}}}}
```

With options:

```wikitext
{{#network:Resource:allenai_allennlp/AllenNLP
|depth=2
|class=knowledge-graph
}}
```

### Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `depth` | How many link levels to include | 1 |
| `class` | CSS class for styling | - |

The graph shows:
- **Nodes** = Wiki pages (click to navigate)
- **Edges** = Links between pages
- **Drag** nodes to rearrange
- **Zoom** with scroll wheel

## Directory Structure

```
local_wiki/
├── docker-compose.yml    # Container definitions
├── .env                  # Your configuration (gitignored)
├── .env.example          # Configuration template
├── start.sh              # Start wiki
├── stop.sh               # Stop wiki
├── reset.sh              # Delete all data
├── mediawiki/            # Docker image files
│   ├── Dockerfile
│   ├── entrypoint.sh
│   └── ...
├── tools/                # Utility scripts
│   ├── mw_client.py      # API client
│   └── recentchanges_pull.py  # Indexer
├── images/               # Uploaded files
├── config/               # Persisted LocalSettings.php (gitignored, survives container recreation)
├── state/                # Indexer state
└── outbox/               # Indexer output
```

## Troubleshooting

### Wiki won't start
```bash
docker compose logs wiki
docker compose logs db
```

### Database issues
```bash
# Full reset (deletes all data)
./reset.sh
./start.sh
```

### API errors
Make sure you're using the correct credentials from `.env`.

### Change port
Edit `.env` and set `WIKI_PORT=9000` (or any free port), then restart:
```bash
./stop.sh
./start.sh
```

## Analytics and ads on the live site

`config/LocalSettings.php` (gitignored, persisted into the container) injects two head tags on every page through `BeforePageDisplay` hooks: the Google Analytics tag (`G-2DPQXX7Z3T`) and the Google AdSense site tag (publisher `ca-pub-1957360810988894`, added 2026-10-09; ad units and Auto ads are configured in the AdSense console, not here). The host nginx (`/etc/nginx/sites-enabled/leeroopedia.com`) serves `/ads.txt` with the AdSense seller line `google.com, pub-1957360810988894, DIRECT, f08c47fec0942fa0` in front of the wiki catch-all. The container's PHP runs with `opcache.validate_timestamps` off, so an edited `LocalSettings.php` is NOT re-read until PHP restarts: run `docker exec wiki_service-wiki-1 apache2ctl -k graceful` (no downtime) after every change; nginx needs `sudo nginx -t && sudo systemctl reload nginx`. Anonymous pages are cached by nginx for 60 s, so a head change shows within a minute.

Both hooks skip the project namespace (`Leeroopedia:` pages), because the AdSense consent message links to the privacy policy and Google requires that page to carry no script that needs consent.

The footer's three policy links (`Leeroopedia:Privacy_policy`, `Leeroopedia:About`, `Leeroopedia:General_disclaimer`) are wiki pages in the project namespace, created 2026-10-12 for the AdSense review. The sync does not mirror that namespace, so they live only in the wiki and its page history. Edit one with the maintenance script, no login needed:

```bash
docker exec -i wiki_service-wiki-1 php maintenance/run.php edit --user Admin --summary "why" "Leeroopedia:Privacy_policy" < page.wiki
```

The same nginx vhost serves `/robots.txt` in front of the catch-all (before it, the path fell through to the wiki and redirected to the Main Page). Articles and `Special:AllPages` are open to every crawler, Mediapartners-Google included; `api.php`, `rest.php`, query-string action URLs and housekeeping Special pages are disallowed. There is no sitemap.

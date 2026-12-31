"""Every agent session with bundled gates starts a gate server, so starting one
must not load the ingestion stack, which only a kg gate's first call needs."""

import json
import subprocess
import sys

INGESTION_STACK = ("neo4j", "weaviate", "pypdf", "kapso.experience.ingest")

PROBE = """
import json, sys
import kapso.gated_mcp.server
print(json.dumps([name for name in sys.argv[1:] if name in sys.modules]))
"""


def test_starting_the_gate_server_does_not_load_the_ingestion_stack():
    # A fresh interpreter: this one has imported the stack for other tests.
    probe = subprocess.run(
        [sys.executable, "-c", PROBE, *INGESTION_STACK],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(probe.stdout) == []

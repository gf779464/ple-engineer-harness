# Copyright 2026 PLE-Engineer-Harness Contributors
# Licensed under the Apache License, Version 2.0.

"""WebSocket server entrypoint for the PLE Engineering Agent Harness."""

from __future__ import annotations

import harness
import taskbridge

if __name__ == "__main__":
  taskbridge.run(harness.solve)

# -*- coding: utf-8 -*-
"""dump_tool_catalogue.py — export the 24 MCP tool schemas to JSON.

Extracts the `_SITE_PROPS`, `_BUILDING_PROP`, `_REPL_COST_PROP` and
`TOOL_SCHEMAS` literals from server.py via the `ast` module and exec's ONLY
those four assignments in a clean namespace. This means:

  * no numpy / openquake import,
  * no cache/engine boot,
  * runs in any Python (base anaconda is fine), in well under a second.

Output: tool_catalogue.json  — the exact list the live server advertises in
its JSON-RPC tools/list response, so the eval scores against the real names.

Usage:  python dump_tool_catalogue.py
"""
import ast
import json
from pathlib import Path

SERVER = Path(__file__).resolve().parents[2] / "server.py"
OUT = Path(__file__).resolve().parent / "tool_catalogue.json"

WANT = {"_SITE_PROPS", "_BUILDING_PROP", "_REPL_COST_PROP", "TOOL_SCHEMAS"}

src = SERVER.read_text(encoding="utf-8")
tree = ast.parse(src)

ns: dict = {}
picked = []
for node in tree.body:
    if isinstance(node, ast.Assign):
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if any(n in WANT for n in names):
            # exec just this statement; ast handles strings containing [ ] correctly
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(SERVER), "exec"), ns)
            picked.extend(n for n in names if n in WANT)

schemas = ns["TOOL_SCHEMAS"]
OUT.write_text(json.dumps(schemas, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"extracted {len(picked)} literals: {picked}")
print(f"wrote {len(schemas)} tool schemas -> {OUT.name}")
print("names:", ", ".join(s["name"] for s in schemas))

# ESHM20 / ESRM20 Explorer — Web interface (Streamlit)

A point-and-click web interface that wraps the same 25-tool MCP server.
Fill in a form for a city + building + return period, or just ask the
chat in plain English — an AI agent picks the right tool, runs it
through the local OpenQuake engine, and shows you the plot + numbers
right in the browser.

No coding required. No file editing required.

---

## First-time setup (one-time, ~5 minutes)

### 1. Make sure the `opensees` conda environment exists

You already have this if you've been using the ESHM20 MCP server
from Claude Desktop. If not, install Miniconda from
<https://docs.conda.io/en/latest/miniconda.html>, then open a
Command Prompt and run:

```cmd
conda create -n opensees -c conda-forge python=3.12 openquake.engine -y
```

### 2. Install the web-interface dependencies

```cmd
conda install -n opensees -c conda-forge streamlit anthropic -y
```

### 3. Get an Anthropic API key

Sign up at <https://console.anthropic.com/>, create an API key,
and copy it. The key looks like `sk-ant-api03-...`.

You will paste this into the sidebar the first time you launch
the app. It is stored only in the browser's session — not on disk.

---

## Daily use

### Launch

Double-click **`run_streamlit.bat`** in the project folder. A black
console window opens and a browser tab opens at
<http://localhost:8501>.

Leave the console window open while you use the app.

### The interface

**Left sidebar:**

- 🔑 **LLM access** — paste your Anthropic key here (only once per session)
- ⚙️ **Output preferences** — colour-blind palette, plot scale, save-to-disk toggle, HTML report toggle
- 🏙️ **Site** — city, country, optional lat/lon override, return period
- 🏗️ **Building** — building type, replacement cost
- 🎯 **Tool choice** — Auto (LLM picks the right tool) or Specific tool (you choose from a dropdown)
- **▶ Run** — submit the form

**Main panel — three tabs:**

- **📊 Results** — every plot + its interpretation + the underlying JSON, in reverse chronological order
- **💬 Chat** — ask anything in plain English. Examples:
  - "PGA in Rome at 975 years"
  - "compare risk for RC vs masonry in Naples, €1 M each"
  - "which GMMs apply at this site?"
  - "use Manea et al. (2022) for the Vrancea / Non-Subduction Deep TRT at Bucharest" (Bucharest's hazard is dominated by Vrancea intermediate-depth seismicity, not shallow crustal sources)
  - "now switch to colour-blind safe palette and re-render"
- **📑 Session report** — see the queue of results, generate a single self-contained HTML report, download it

### Stopping

Press **Ctrl + C** in the black console window. Or just close the window.

---

## Security — where does your API key live?

| Stage | Storage |
|---|---|
| You type the key into the top-bar text box | Held in the Streamlit server's RAM (`st.session_state["api_key"]`) |
| You click 🗑️ next to the key field | Cleared from RAM immediately, and `OPENROUTER_API_KEY` / `ANTHROPIC_API_KEY` env vars (if any) are unset for this process |
| You close the console window (Ctrl+C or the X) | The Streamlit process dies; RAM is reclaimed; the key is gone |
| You launch `run_streamlit.bat` again | You start with an empty key field |

The launcher (`run_streamlit.bat`) **does not store the key**. It uses `setlocal` so any env-var change it makes affects only that single console window and is reverted on `endlocal`. No key is ever written to disk by this application.

If you've pasted a key into a chat, a screenshot, or any other shared surface, treat it as **public** and rotate it at <https://openrouter.ai/keys> or <https://console.anthropic.com/>.

## What does it cost?

The LLM call to Anthropic is the only cloud cost. Typical query:

| Action | LLM tokens | Cost (≈ Sonnet 4.6) |
|---|---|---|
| Auto-pick a tool, run, summarise | ~5 k in + 1 k out | ~$0.02 |
| Multi-tool conversation (5 turns) | ~25 k in + 5 k out | ~$0.10 |

All the hazard math runs locally — no extra cost beyond your laptop.

The first PSHA call at a new city takes 30–600 seconds (cold cache).
Every subsequent call at the same city returns in under a second.

---

## Troubleshooting

**"streamlit is not recognised as an internal or external command"**

You forgot to install the dependencies. Run step 2 in
*First-time setup* above.

**"API authentication failed"**

The Anthropic key in the sidebar is wrong or expired. Generate a new
key at <https://console.anthropic.com/> and paste it.

**"Could not locate '..." (city)**

The geocoder couldn't find the city. Try adding the country, or use
the **Latitude (override)** and **Longitude (override)** fields with
manual coordinates.

**"PSHA failed: ..." after a long wait**

The ESHM20 source files may not be downloaded yet. In the chat, type:
> "download the ESHM20 data"

This is needed once. Subsequent launches reuse the local cache.

**The browser tab doesn't open**

Open <http://localhost:8501> manually in any browser.

**The app feels slow on the first run**

The first time you open it, the OpenQuake engine loads (~10 s) and
the L1 cache initialises. After that, switching between tools is
instantaneous unless a fresh PSHA is needed.

---

## What's under the hood?

- **UI:** Streamlit 1.57.
- **LLM:** Anthropic Claude (Sonnet 4.6 default; Opus 4.7 + Haiku 4.5 also selectable).
- **Tool routing:** native Anthropic tool-use; the LLM emits structured tool calls, we dispatch to the local Python functions, return JSON.
- **Hazard engine:** OpenQuake hazardlib (Pagani et al., 2014) — the same as the MCP server.
- **Plots:** Matplotlib, rendered server-side and embedded as PNG.
- **Report:** self-contained HTML with embedded base64 PNGs, grouped by site.
- **No telemetry**, no usage tracking, no data sent anywhere except to the LLM (Anthropic) when you click Run or send a chat message.

---

## File layout (for the curious)

```
ESHM20 MCP/
├── streamlit_app.py          ← the web app
├── run_streamlit.bat         ← Windows one-click launcher
├── STREAMLIT_README.md       ← this file
├── server.py                 ← the MCP server (used by both CLI and web)
├── ... (all 25 tool implementations)
└── reports/<session_id>/     ← plots + HTML reports
```

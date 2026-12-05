\# Sugam Saathi — Architectural Invariants

\- Target runtime: Google Cloud Run (`asia-south1`), single FastAPI container (`main.py`) serving `static/index.html` at `/`.

\- Zero paid external APIs: No PostgreSQL, no Firestore, no Google Maps API, no Cloud TTS/STT.

\- `metro\_data.json` is the deterministic source of truth for Pune Metro lines, Civil Court interchange paths, and station facilities. Gemini (`gemini-2.5-flash` via `google-genai`) only performs multimodal sign/ticket extraction, grounded Q\&A, and Marathi/Hindi/English explanations.

\- Use browser-native `window.speechSynthesis` for read-aloud, HTML5 `<canvas>` for client-side image compression (<250 KB), and `localStorage` for offline caching of the last 3 scans.

\- Do not run terminal commands or browser tests automatically unless asked; only create/edit the requested files cleanly.


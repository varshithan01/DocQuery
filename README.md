# DocQuery

DocQuery indexes PDF, TXT, and Markdown files and answers questions using
retrieved passages with inspectable citations. Each question is scoped to the
uploaded document.

## Setup

1. Start a compatible **LLM-Gateway** that accepts `POST /v1/chat`, an
   `x-api-key` header, and returns a JSON `reply`.
2. Copy `.env.example` to `.env` and set `GATEWAY_KEY` to the gateway API key.
   For Docker, the default gateway URL is
   `http://host.docker.internal:8000`; update `GATEWAY_URL` if needed.
3. Build and start the app with Docker Compose:

   ```powershell
   docker compose up --build
   ```

4. Open <http://127.0.0.1:8001>.

The Docker build installs the pinned frontend dependencies and builds the
single-file React UI before packaging it with the FastAPI app. Chroma data is
persisted in a Docker volume.

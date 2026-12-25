# Despliegue local con Docker Compose

Todo el sistema arranca con un comando: tres contenedores en una red interna de compose.

| Servicio | Imagen | Puerto en el host | Papel |
|---|---|---|---|
| `frontend` | `./frontend` (Streamlit) | **8501** (único publicado) | Punto de entrada: transcripción → estimación → revisión humana |
| `ai-service` | `./ai-service` (FastAPI + LangGraph) | ninguno | Supervisor multiagente; solo accesible desde la red interna y con `X-Service-Token` |
| `postgres` | `pgvector/pgvector:pg16` | ninguno | BBDD vectorial (embeddings) y relacional (checkpoints de LangGraph) |

Flujo: usuario → `frontend` → `ai-service` (con token) → `postgres` (búsqueda híbrida + checkpointer) → respuesta.

## Arranque

```bash
cp .env.example .env      # rellena OPENAI_API_KEY, AI_SERVICE_TOKEN y POSTGRES_*
docker compose build
docker compose up -d
```

Si se arranca con la BBDD vacía, cargar una vez los presupuestos históricos:

```bash
docker compose exec ai-service python scripts/ingest_budgets.py
```

`alembic upgrade head` se ejecuta en cada arranque del servicio IA y es idempotente.

## Comprobaciones

1. **Servicios arriba y sanos.**
   ```bash
   docker compose ps   # los 3 en "Up (healthy)"
   ```
2. **El frontend responde desde el host:** http://localhost:8501.
3. **El servicio IA no es accesible desde el host**, pero sí desde la red interna, y solo con token:
   ```bash
   curl -s -m 3 http://localhost:8000/health || echo "not reachable from the host: OK"
   docker compose exec frontend python -c "import httpx; print('health', httpx.get('http://ai-service:8000/health').status_code); print('no token', httpx.post('http://ai-service:8000/supervisor/estimate', json={}).status_code)"
   # expected: health 200 / no token 401
   ```
4. **Estimación end-to-end desde la interfaz.** Con `ai-service/data/transcripts/sample_transcript_edge_case.txt`, el grafo se pausa para revisión humana (confianza < 0.6, componentes sin precedente). Con `adjust` y unas horas para esos componentes, termina `validated`.
5. **Persistencia tras reinicio.**
   ```bash
   docker compose down && docker compose up -d
   ```
   Al abrir el mismo `estimation_id` desde la barra lateral aparece la estimación intacta. Una estimación que estaba pausada sigue esperando la decisión: el estado vive en el checkpointer de Postgres, en el volumen `postgres_data`.

## Desarrollo sin el contenedor del servicio IA

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d postgres   # publishes 5432 on 127.0.0.1 only
cd ai-service && uv sync
uv run uvicorn app.main:app --reload
uv run pytest
```

## Decisiones

- **Streamlit como entrada pública en lugar de Rails.** El proyecto no tiene backend de negocio. Streamlit cumple el patrón del ejercicio: es lo único publicado y habla con el servicio IA por la red interna con token. No tiene usuarios ni persistencia propia: es el hueco que llenaría un backend de negocio real.
- **Un único Postgres con pgvector.** El servicio IA guarda embeddings y checkpoints en el mismo servidor. Menos piezas; el enunciado lo permite cuando el motor vectorial es pgvector.
- **El token falla cerrado.** Si `AI_SERVICE_TOKEN` está vacío en el servidor, se rechaza a todos. La comparación se hace en tiempo constante. `/health` queda abierto para el healthcheck.
- **Imagen del servicio IA:**
  - uv con `uv.lock --frozen`, para tener las mismas versiones que en local;
  - dependencias antes que código, por la caché de capas;
  - el modelo del reranker se descarga al construir (`HF_HUB_OFFLINE=1` en ejecución);
  - se ejecuta con un usuario sin privilegios.
- **Orden de arranque con `depends_on: condition: service_healthy`:** postgres → ai-service → frontend.

## Problemas encontrados

| Problema | Causa | Solución |
|---|---|---|
| `ImportError: no pq wrapper available` en la imagen | psycopg (checkpointer) necesita libpq; en WSL estaba instalada, en `python:3.12-slim` no | Declarar `psycopg[binary]`, que trae libpq dentro |
| 401 `expired_secret_key` | Clave de OpenAI caducada | Renovarla en `.env`; `docker compose up -d ai-service` (sin reconstruir) |
| 404 `model_not_found` para `gpt-5-mini` | OpenAI retiró el modelo | `gpt-5.4-mini` por defecto; se puede cambiar con `AGENT_MODEL` sin reconstruir |
| La BBDD no acepta otra contraseña | `POSTGRES_PASSWORD` solo se aplica al crear el volumen | Usar en `.env` las credenciales con las que se creó el volumen |
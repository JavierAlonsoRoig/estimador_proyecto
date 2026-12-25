# Estimador AI · Sesión 14: supervisor multiagente con revisión humana

A partir de la transcripción de una reunión de descubrimiento, estima en horas el proyecto de software
contrastándolo con presupuestos históricos. Un **supervisor** coordina a cuatro especialistas en un grafo
LangGraph en estrella. Si la estimación no es fiable, el grafo **se pausa** hasta que una persona la aprueba,
la ajusta o la rechaza.

## Arquitectura

```
                         ┌──────────────────────────┐
             ┌──────────►│ requirements_extractor   │ LLM: requisitos → componentes
             │           └────────────┬─────────────┘
             │           ┌────────────▼─────────────┐
             ├──────────►│ budget_searcher          │ tool: search_budgets
 START ─► supervisor     └────────────┬─────────────┘
          (LLM + frenos) ┌────────────▼─────────────┐
             ├──────────►│ estimate_generator       │ LLM elige referencias + tool: calculate_estimate
             │           └────────────┬─────────────┘
             │           ┌────────────▼─────────────┐
             ├──────────►│ coherence_validator      │ tool: validate_estimate
             │           └──────────────────────────┘
             │   (cada especialista vuelve SIEMPRE al supervisor)
             └─"finish"─► human_review_gate ──► finalize ──► END
                          interrupt() si hace falta
```

- **Supervisor** ([app/graph/supervisor.py](app/graph/supervisor.py)): un LLM pequeño propone el siguiente
  especialista a partir de un resumen del estado. Devuelve `Command(goto=..., update=...)` porque el destino es
  dinámico. Tres frenos deterministas deciden si la propuesta se mantiene:
  1. presupuesto de pasos (`SUPERVISOR_MAX_STEPS`);
  2. guarda de legalidad (prerrequisitos; cada especialista actúa una sola vez);
  3. escalera de fallback si el router falla.

  Cada decisión queda en `routing_history` con su `source` (`llm`, `fallback` o `limit`).
- **Mínimo privilegio** ([app/graph/privilege.py](app/graph/privilege.py)): `AGENT_TOOL_GRANTS` dice qué tool
  puede usar cada agente. Toda llamada pasa por `guarded_dispatch`, que deniega antes de ejecutar (fail closed)
  y deja rastro en `agent_actions`. `verify_tool_grants()` hace fallar el arranque si un permiso nombra una tool
  inexistente.
- **El LLM nunca pone números.** Extrae, agrupa y elige ids. Las horas salen de los presupuestos históricos y
  las calcula [app/graph/tools.py](app/graph/tools.py): mediana de las referencias + 15 % de contingencia.
- **Confianza determinista** (`validate_estimate`): referencia strong = 1.0, partial = 0.6, sin referencia = 0,
  y −0.1 por cada aviso. El validador escribe hechos; el veredicto lo da la puerta humana.
- **Human in the loop** ([app/graph/gate.py](app/graph/gate.py)): pausa si se cumple alguna de estas condiciones:
  - confianza < 0.6;
  - menos del 50 % de componentes con precedente;
  - referencias que difieren más de 3×;
  - hubo errores de proceso.

  `interrupt()` vuelve a ejecutar el nodo entero al reanudar, así que antes de él no se escribe nada en el estado.
- **Checkpointer Postgres** ([app/graph/checkpointer.py](app/graph/checkpointer.py)): la pausa sobrevive entre
  peticiones y reinicios. Cada estimación es un `thread_id`.
- **Observabilidad**: Logfire. Hay un span por agente, otro por tool y otro por llamada a OpenAI, además de un
  evento `route step N` por decisión del supervisor.

## Estructura

```
app/
  main.py                  FastAPI: lifespan (checkpointer + grafo compilado), request_id, routers
  config.py                settings (.env)
  graph/
    state.py               EstimationState (datos) + SupervisorState (coordinación)
    context.py             GraphContext: sesión BD, embedder, reranker, cliente OpenAI (no se checkpointea)
    supervisor.py          router LLM + 3 frenos
    agents.py              los 4 especialistas
    steps.py               pasos LLM compartidos (structured outputs) y blindaje de su salida
    prompts.py             prompts de los especialistas
    tools.py               search_budgets · calculate_estimate · validate_estimate
    privilege.py           permisos por agente + guarded_dispatch
    gate.py                review_reasons · human_review_gate · finalize
    build.py               cableado de la estrella
    checkpointer.py        AsyncPostgresSaver
    router.py              API /supervisor
  retrieval/               búsqueda híbrida (vector + full text, RRF) + reranker cross-encoder
  embedding_pipeline/      chunker, embedder y POST /embeddings/ingest
scripts/
  ingest_budgets.py        carga data/budgets_sample.json vía la API
  run_supervisor.py        ejecuta el grafo en local; si pausa, pide la decisión por consola
  demo_api.py              cliente HTTP: start → GET → resume (adjust) → resume otra vez (409)
tests/                     sin red ni Postgres: LLM con guion + InMemorySaver
data/                      presupuestos históricos y transcripciones de ejemplo
traces/                    estados finales de las ejecuciones entregadas
```

## Puesta en marcha

```bash
cp .env.example .env               # OPENAI_API_KEY (y LOGFIRE_TOKEN si quieres trazas)
docker compose up -d               # Postgres + pgvector
uv sync
uv run alembic upgrade head
uv run uvicorn app.main:app --reload          # http://127.0.0.1:8000/docs
uv run python scripts/ingest_budgets.py       # una vez, con la API levantada
```

## Uso

```bash
# En local, sin API: pide la decisión por consola si el grafo se pausa
uv run python scripts/run_supervisor.py edge_case
uv run python scripts/run_supervisor.py complex --decision adjust --adjust-hours 250 --note "manual"

# Contra la API
uv run python scripts/demo_api.py edge_case

# Tests (no gastan tokens)
uv run pytest
```

| Método | Ruta | Qué hace |
|---|---|---|
| `POST` | `/supervisor/estimate` | Arranca una estimación. Devuelve `validated` o `awaiting_human_review` con `pending_review` |
| `POST` | `/supervisor/estimate/{estimation_id}/resume` | `{"action": "approve" \| "adjust" \| "reject", "hours_overrides": {...}, "note": "..."}`. Devuelve 404 si no existe y 409 si no está en pausa |
| `GET` | `/supervisor/estimate/{estimation_id}` | Estado actual, leído del checkpoint |
| `POST` | `/embeddings/ingest` | Ingesta de un presupuesto histórico |

## Resultados (gpt-5-mini)

| Transcripción | Ruta | Resultado |
|---|---|---|
| simple | 5 decisiones `llm`, sin pausa | `validated`, 138 h, confianza 1.0 |
| edge_case | pausa por baja confianza → `adjust` | `validated`, 945.5 h |
| complex | pausa (confianza 0.15, grounded 0.25) | necesita estimación manual |

## Decisiones y límites

- **Supervisor frente a workflow.** Con la guarda de legalidad, en este dominio el orden es casi fijo y el
  supervisor se comporta como un workflow. Es deliberado: el LLM aporta la explicación de cada paso y el patrón
  queda listo para especialistas opcionales (p. ej. repetir la búsqueda con otra query), pero quien manda son
  los frenos.
- **`wide_range`** solo compara las referencias que eligió el LLM. Si eligió una sola, no puede saltar.
- **Búsqueda secuencial** por componente. Paralelizarla con `Send` es un cambio local en `budget_searcher`.
- Los umbrales de relevancia (logit del cross-encoder ≥ 0 strong, ≥ −5 partial) son heurísticos, sacados de
  las ejecuciones de la sesión 10.

## Decisiones del schema

**Dos tablas (`documents` y `chunks`) en vez de una.** Un presupuesto produce N chunks. Con una sola tabla, la metadata del documento se repetiría en cada fila y no habría integridad referencial. Con dos tablas y una FK con `ON DELETE CASCADE`, borrar un presupuesto borra automáticamente todos sus chunks.

**`source_path` único.** La referencia solo pone un índice normal; usamos `UNIQUE`. Así no se puede ingerir dos veces el mismo fichero, y la restricción ya crea el índice para buscar por ruta. Para reingerir un documento, se borra y se vuelve a insertar: el `CASCADE` se encarga de los chunks antiguos.

**`metadata` JSONB en ambas tablas.** La metadata estable (tipo de documento, tipo de chunk, fechas) va en columnas tipadas. La variable, o la que el chunker puede enriquecer (tags, alcance, tecnologías mencionadas), va en JSONB con `'{}'` por defecto. El índice GIN sobre `chunks.metadata` permite filtrar por cualquier clave sin migrar el schema cada vez.

**`token_count` en `chunks`.** Es un añadido nuestro. Guardar el número de tokens al ingerir permite controlar el presupuesto de contexto al montar el prompt sin volver a tokenizar cada chunk en cada consulta.

**`vector(1536)`.** Es la dimensión de `text-embedding-3-small`. Va fija en el schema (`EMBEDDING_DIM` en `app/models.py`) porque cambiarla obliga a volver a calcular los embeddings de todo el corpus; no es algo que vaya a cambiar en caliente.

**`embedding` nullable.** Permite insertar un chunk y calcular su embedding después, por ejemplo si la llamada a la API falla. En este ejercicio ingerimos chunk y embedding a la vez, en la misma transacción, pero así queda preparada la ingesta asíncrona de sesiones posteriores.

**Índices sobre `chunks`.** Hay uno en `document_id` para la FK y los borrados en cascada, otro en `chunk_type` porque filtraremos por tipo, y el GIN sobre `metadata`.

**Sin índice vectorial.** Es deliberado: con pocos chunks, la búsqueda exacta es suficiente. El índice (HNSW o IVFFlat) se añade en el directo.

**Extensión `vector`.** La primera migración ejecuta `CREATE EXTENSION IF NOT EXISTS vector` antes de crear las tablas. La imagen `pgvector/pgvector` trae la extensión instalada, pero hay que activarla en cada base de datos.

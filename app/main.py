"""Первый этап. Явно выбранный инструмент выполняется через внутренний HTTP API."""
from typing import Literal

import httpx
import requests
from fastapi import FastAPI, Header, HTTPException, Path
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.dialogs import create_dialog_router, dialog_lifespan
from app.knowledge import application_lifespan, create_knowledge_router, knowledge_health
from app.agent import agent_lifespan, create_agent_router, local_llm_health, AgentTimingMiddleware
from app.memory import create_memory_router, memory_health
from app.tickets import create_ticket_router
from starlette.concurrency import run_in_threadpool

api = FastAPI(title="NimbusDesk · учебный пример", lifespan=agent_lifespan)
provider = TracerProvider(resource=Resource.create({"service.name": "nimbus-app"}))
# Адрес внутренний, поэтому соединяемся с Jaeger напрямую.
local_session = requests.Session()
local_session.trust_env = False
provider.add_span_processor(BatchSpanProcessor(
    OTLPSpanExporter(endpoint="http://jaeger:4318/v1/traces", timeout=3, session=local_session),
    schedule_delay_millis=500,
))
tracer = provider.get_tracer("nimbus")


async def fetch(path, authorization=""):
    try:
        async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
            r = await client.get("http://domain:9001" + path, headers={"Authorization": authorization})
    except httpx.RequestError:
        raise HTTPException(503, "Сервис временно недоступен") from None
    if r.status_code >= 500:
        raise HTTPException(503, "Проверьте domain и make seed")
    if r.status_code != 200:
        raise HTTPException(r.status_code, "Нет доступа или объект не найден")
    return r.json()


@api.get("/health")
async def health():
    details = await fetch("/health")
    try:
        async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
            response = await client.get("http://jaeger:16686/api/services")
            response.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(503, "Jaeger недоступен") from None
    return {
        **details, "app": "ok", "jaeger": "ok", "llm": await local_llm_health(),
        "knowledge": await run_in_threadpool(knowledge_health),
        "memory": await run_in_threadpool(memory_health),
    }


async def run(name, path, auth):
    with tracer.start_as_current_span("request") as span:
        with tracer.start_as_current_span(name):
            data = await fetch(path, auth)
        return {"trace_id": format(span.get_span_context().trace_id, "032x"), "result": data}


@api.get("/account")
async def account(authorization: str = Header("")):
    return await run("get_account", "/account", authorization)


@api.get("/status/{service}")
async def status(service: Literal["auth", "upload", "search"], authorization: str = Header("")):
    return await run("get_service_status", "/status/" + service, authorization)


@api.get("/tickets/{ticket_id}")
async def ticket(ticket_id: str = Path(pattern="^T[0-9]{1,30}$"), authorization: str = Header("")):
    return await run("get_ticket", "/tickets/" + ticket_id, authorization)

# BEGIN HW3 STEP 9: dialogs
api.include_router(create_dialog_router(tracer, fetch))
# END HW3 STEP 9: dialogs

# BEGIN HW3 STEP 10: knowledge
api.include_router(create_knowledge_router(tracer, fetch))
# END HW3 STEP 10: knowledge

# BEGIN HW3 STEP 11: local agent
api.include_router(create_agent_router(tracer, fetch))
api.add_middleware(AgentTimingMiddleware)
# END HW3 STEP 11: local agent

# BEGIN HW3 STEP 12: persistent user memory
api.include_router(create_memory_router(tracer, fetch))
# END HW3 STEP 12: persistent user memory

# BEGIN HW3 STEP 13: reviewed ticket proposals
api.include_router(create_ticket_router(tracer, fetch))
# END HW3 STEP 13: reviewed ticket proposals

"""HTTP-сервис предметной области. Роль и организация определяются по токену."""
import os
from contextlib import asynccontextmanager
from typing import Literal
from secrets import compare_digest

from fastapi import Depends, FastAPI, Header, HTTPException

from app import store, domain_tickets

USERS = ("alice", "anton", "olga", "boris")
TOKENS = {u: os.environ["TOKEN_" + u.upper()] for u in USERS}
if len(set(TOKENS.values())) != len(USERS) or not all(TOKENS.values()):
    raise ValueError("Задайте разные непустые токены")


@asynccontextmanager
async def lifespan(_):
    store.initialize()
    domain_tickets.initialize()
    yield


api = FastAPI(lifespan=lifespan)


def current_user(authorization: str = Header("")):
    for name, token in TOKENS.items():
        if compare_digest(authorization.encode(), ("Bearer " + token).encode()):
            person = store.find("identities", name)
            if person:
                return person
            raise HTTPException(503, "Выполните make seed")
    raise HTTPException(401, "Требуется действующий токен")


@api.get("/health")
def health():
    with store.connect() as db:
        version = db.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
    if not version:
        raise HTTPException(503, "pgvector недоступен")
    return {"domain": "ok", "db": "ok", "pgvector": version[0],
            "seeded": store.find("identities", "alice") is not None}


@api.get("/account")
def account(user=Depends(current_user)):
    return store.find("accounts", user["tenant_id"])


@api.get("/status/{service}")
def status(service: Literal["auth", "upload", "search"], user=Depends(current_user)):
    region = account(user)["region"]
    return store.find("service_statuses", service + "/" + region)


@api.get("/tickets/{ticket_id}")
def ticket(ticket_id: str, user=Depends(current_user)):
    item = store.find("tickets", ticket_id)
    if not item or item["tenant_id"] != user["tenant_id"] or (
        item["user_id"] != user["user_id"] and user["role"] != "operator"
    ):
        raise HTTPException(404, "Обращение недоступно")
    return item

# BEGIN HW3 STEP 9: identity
@api.get("/identity")
def identity(user=Depends(current_user)):
    """Идентичность определяет проверенный Bearer-токен."""
    return user
# END HW3 STEP 9: identity

# BEGIN HW3 STEP 13: confirmed idempotent ticket creation
api.include_router(domain_tickets.create_domain_ticket_router(current_user))
# END HW3 STEP 13: confirmed idempotent ticket creation

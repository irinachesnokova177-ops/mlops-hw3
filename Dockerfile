FROM python:3.12.11-slim-bookworm
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt requirements.search.txt .
RUN --mount=type=secret,id=proxy_ca \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi && \
    python -m pip install --no-cache-dir -r requirements.txt -r requirements.search.txt
COPY --chown=10001:10001 app/ app/
RUN mkdir -p /srv/models && chown 10001:10001 /srv/models
COPY --chown=10001:10001 tests_agent/ tests_agent/
USER 10001

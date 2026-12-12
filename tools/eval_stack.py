#!/usr/bin/env python3
"""Separate Docker evaluation stack and a fresh PostgreSQL DB per attempt.

Use only through ``with EvalStack(root) as stack``. No destructive reset of the
normal project exists here. A case database is cloned from a seeded, immutable
template; all case databases remain available for inspection after the run.
"""
from contextlib import suppress
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import secrets
import subprocess
import sys
import tempfile
from uuid import UUID, uuid4


USERS = ("alice", "anton", "olga", "boris")
ENV_KEYS = {"POSTGRES_PASSWORD", "TICKET_API_KEY", *("TOKEN_" + user.upper() for user in USERS),
            "NIMBUS_EVAL_IMAGE", "NIMBUS_MODEL_VOLUME", "NIMBUS_DB_NAME", "NIMBUS_AGENT_CONFIG"}
SECRET_KEYS = {"POSTGRES_PASSWORD", "TICKET_API_KEY", *("TOKEN_" + user.upper() for user in USERS)}
PROFILES = ("baseline", "candidate")
METADATA_SQL = """CREATE TABLE IF NOT EXISTS eval_metadata (
    singleton integer PRIMARY KEY CHECK(singleton=1),
    body jsonb NOT NULL
)"""


class StackError(RuntimeError):
    pass


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _database(value, *, administrative=False):
    if administrative and value == "postgres":
        return value
    if not isinstance(value, str) or not re.fullmatch(r"hw3_eval_[a-z0-9_]{1,53}", value):
        raise StackError("Операция разрешена только в отдельной оценочной базе hw3_eval_…")
    return value


def _profile(value):
    if value not in PROFILES:
        raise StackError("CONFIG должен быть baseline или candidate")
    return value


def _literal(value):
    # Only trusted CLI fixtures and validated identifiers reach this helper.
    if not isinstance(value, str) or "\x00" in value:
        raise StackError("Некорректное строковое значение проверки")
    return "'" + value.replace("'", "''") + "'"


def _identifier(value):
    return '"' + _database(value) + '"'


def _redact(value, hidden):
    if isinstance(value, str):
        for secret in hidden:
            value = value.replace(secret, "[СКРЫТО]")
        return value
    if isinstance(value, dict):
        return {str(key): _redact(item, hidden) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, hidden) for item in value]
    return value


class EvalStack:
    base_url = "http://127.0.0.1:9100"
    jaeger_url = "http://127.0.0.1:17686"

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.project = "nimbus-hw3-eval-" + _hash(str(self.root).encode())[:8]
        self.env_path = self.root / "config" / "eval.env"
        self.lock_path = self.root / "config" / "eval.lock"
        self.values = {}
        self.database = None
        self.profile = "baseline"
        self.template = None
        self.manifest = {}
        self._lock = None
        self._prepared = False

    def __enter__(self):
        if self.lock_path.parent.is_symlink():
            raise StackError("Папка config оценочного стенда не должна быть символической ссылкой")
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.is_symlink() or self.env_path.is_symlink():
            raise StackError("Файлы настроек оценки не должны быть символическими ссылками")
        self._lock = self.lock_path.open("a+", encoding="utf-8")
        os.chmod(self.lock_path, 0o600)
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            self._lock = None
            raise StackError("Другой прогон оценки или нагрузки уже использует этот стенд") from None
        return self

    def __exit__(self, *_):
        if self._lock is not None:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None

    def _locked(self):
        if self._lock is None:
            raise StackError("EvalStack необходимо использовать внутри with")

    def safe(self, value):
        hidden = [self.values[name] for name in SECRET_KEYS if self.values.get(name)]
        return _redact(value, hidden)

    def _command(self, arguments, *, input_text=None, timeout=120, environment=None):
        self._locked()
        if not isinstance(arguments, list) or any(not isinstance(value, str) for value in arguments):
            raise StackError("Команда должна быть списком строк")
        try:
            result = subprocess.run(arguments, cwd=self.root, input=input_text, text=True,
                                    capture_output=True, timeout=timeout, check=False, env=environment)
        except subprocess.TimeoutExpired:
            raise StackError("Истёк срок команды оценочного стенда. Его данные сохранены.") from None
        except OSError:
            raise StackError("Не удалось запустить Docker. Проверьте Docker Desktop и make health.") from None
        if result.returncode:
            message = (result.stderr or result.stdout)[-4000:]
            raise StackError("Команда оценочного стенда завершилась ошибкой:\n" + self.safe(message))
        if len(result.stdout.encode("utf-8")) > 64 * 1024 * 1024:
            raise StackError("Ответ оценочного стенда слишком велик")
        return result.stdout

    def _compose(self, arguments, *, input_text=None, timeout=120):
        environment = os.environ.copy()
        # Exported normal-project secrets otherwise override --env-file in
        # Compose. All evaluation substitutions must come from its own file.
        for name in ENV_KEYS:
            environment.pop(name, None)
        return self._command(["docker", "compose", "--project-name", self.project,
            "--env-file", str(self.env_path), "-f", str(self.root / "compose.eval.yaml"),
            *arguments], input_text=input_text, timeout=timeout, environment=environment)

    def _sql(self, statement, database="postgres", *, readonly=False):
        database = _database(database, administrative=True)
        if not isinstance(statement, str):
            raise StackError("Некорректная проверка PostgreSQL")
        if readonly:
            statement = "BEGIN READ ONLY; SET LOCAL statement_timeout='15000ms';\n" + statement + "\nCOMMIT;"
        return self._compose(["exec", "-T", "db", "psql", "-XqtA", "-v", "ON_ERROR_STOP=1",
                              "-U", "student", "-d", database], input_text=statement, timeout=40).strip()

    def _json_sql(self, statement, database=None):
        database = database or self.database
        if database is None:
            raise StackError("Оценочная база ещё не выбрана")
        try:
            return json.loads(self._sql(statement, database, readonly=True))
        except (ValueError, TypeError):
            raise StackError("PostgreSQL вернул некорректные данные проверки") from None

    def _save_env(self):
        if set(self.values) != ENV_KEYS:
            raise StackError("Неполный состав настроек оценочного стенда")
        if any(not re.fullmatch(r"[A-Za-z0-9_.:/-]{1,512}", value) for value in self.values.values()):
            raise StackError("Недопустимое значение в настройках оценочного стенда")
        if self.env_path.is_symlink():
            raise StackError("Настройки оценки не должны быть символической ссылкой")
        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        content = "# Local evaluation secrets; do not commit.\n" + "".join(
            key + "=" + self.values[key] + "\n" for key in sorted(self.values))
        temporary = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.env_path.parent,
                                             prefix=".eval-env-", delete=False) as output:
                temporary = Path(output.name)
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.env_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def _load_or_create_secrets(self):
        if self.env_path.exists():
            values = {}
            for line in self.env_path.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                key, separator, value = line.partition("=")
                if not separator or key not in ENV_KEYS or key in values:
                    raise StackError("Повреждены настройки config/eval.env; не удаляйте их при существующей оценочной БД")
                values[key] = value
            if set(values) != ENV_KEYS or any(not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", values[key]) for key in SECRET_KEYS):
                raise StackError("В config/eval.env отсутствуют необходимые настройки")
            self.values = values
            os.chmod(self.env_path, 0o600)
        else:
            volumes = self._command(["docker", "volume", "ls", "--filter",
                "label=com.docker.compose.project=" + self.project, "--format", "{{.Name}}"])
            if volumes.strip():
                raise StackError("Оценочная БД уже существует, но config/eval.env отсутствует. Восстановите этот локальный файл.")
            self.values = {key: secrets.token_urlsafe(32) for key in SECRET_KEYS}

    def _normal_runtime(self):
        identifier = self._command(["docker", "compose", "ps", "-q", "app"]).strip()
        if not re.fullmatch(r"[0-9a-f]{12,64}", identifier):
            raise StackError("Сначала выполните make up: нужен работающий обычный контейнер app и его модель поиска")
        image = self._command(["docker", "inspect", "--format", "{{.Image}}", identifier]).strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise StackError("Не удалось зафиксировать образ приложения")
        try:
            mounts = json.loads(self._command(["docker", "inspect", "--format", "{{json .Mounts}}", identifier]))
            matching = [item for item in mounts if item.get("Destination") == "/srv/models" and item.get("Type") == "volume"]
            volume = matching[0]["Name"] if len(matching) == 1 else None
        except (ValueError, TypeError, KeyError):
            volume = None
        if not isinstance(volume, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,254}", volume):
            raise StackError("Не найден именованный том с моделью поиска обычного приложения")
        # A hash-specific local tag stops a later build from changing this run.
        tag = "nimbus-hw3-eval:" + image.removeprefix("sha256:")
        self._command(["docker", "image", "tag", image, tag])
        return image, tag, volume

    def _fingerprint(self, image):
        names = ("data/service_state.json", "data/knowledge.jsonl", "app/model_config.json", "app/search_config.json")
        files = {}
        for name in names:
            path = self.root / name
            if not path.is_file() or path.is_symlink():
                raise StackError("Не найден обычный файл " + name)
            files[name] = _hash(path.read_bytes())
        return _hash(_canonical({"image": image, "files": files, "template_format": 1}).encode()), files

    def _stop_runtime(self):
        self._compose(["stop", "-t", "10", "app", "domain"], timeout=50)

    def _metadata(self, database):
        return self._json_sql("SELECT body FROM eval_metadata WHERE singleton=1;", database)

    def _assert_owned(self, database, *, template=False):
        database = _database(database)
        metadata = self._metadata(database)
        role = "template" if template else "case"
        if (not isinstance(metadata, dict) or metadata.get("project") != self.project
                or metadata.get("database") != database or metadata.get("role") != role):
            raise StackError("Не подтверждена принадлежность базы этому оценочному стенду")
        return metadata

    def _write_metadata(self, database, value):
        self._sql(METADATA_SQL + ";\nINSERT INTO eval_metadata(singleton,body) VALUES(1,"
                  + _literal(_canonical(value)) + "::jsonb) ON CONFLICT(singleton) DO UPDATE SET body=excluded.body;", database)

    def _activate(self, database, profile, *, template=False):
        database, profile = _database(database), _profile(profile)
        if not template:
            self._assert_owned(database)
        self._stop_runtime()
        self.values.update(NIMBUS_DB_NAME=database, NIMBUS_AGENT_CONFIG=profile)
        self._save_env()
        self._compose(["up", "-d", "--no-build", "--wait", "--wait-timeout", "90", "domain", "app"], timeout=120)
        self.database, self.profile = database, profile

    def prepare(self):
        self._locked()
        if self._prepared:
            return dict(self.manifest)
        if not (self.root / "compose.eval.yaml").is_file() or not (self.root / "config/ollama.json").is_file():
            raise StackError("Нужны compose.eval.yaml и уже настроенная локальная модель config/ollama.json")
        image, tag, volume = self._normal_runtime()
        fingerprint, files = self._fingerprint(image)
        self.template = "hw3_eval_tpl_" + fingerprint[:20]
        self._load_or_create_secrets()
        self.values.update(NIMBUS_EVAL_IMAGE=tag, NIMBUS_MODEL_VOLUME=volume,
                           NIMBUS_DB_NAME=self.template, NIMBUS_AGENT_CONFIG="baseline")
        self._save_env()
        print("Оценочный стенд: " + self.project + ". Обычная БД проекта остаётся отдельной.", flush=True)
        self._compose(["up", "-d", "--no-build", "--wait", "--wait-timeout", "90", "db", "jaeger"], timeout=120)
        exists = self._sql("SELECT count(*) FROM pg_database WHERE datname=" + _literal(self.template) + ";")
        if exists == "0":
            self._stop_runtime()
            self._sql("CREATE DATABASE " + _identifier(self.template) + ";")
            metadata = {"project": self.project, "database": self.template, "role": "preparing",
                        "fingerprint": fingerprint, "image_id": image, "files": files,
                        "created_at": datetime.now(timezone.utc).isoformat()}
            self._write_metadata(self.template, metadata)
        elif exists == "1":
            metadata = self._metadata(self.template)
            if (not isinstance(metadata, dict) or metadata.get("project") != self.project
                    or metadata.get("database") != self.template or metadata.get("fingerprint") != fingerprint
                    or metadata.get("role") not in ("preparing", "template")):
                raise StackError("Не подтверждена исходная база этого оценочного стенда")
        else:
            raise StackError("Не удалось проверить существование оценочной базы")
        if metadata["role"] == "preparing":
            print("Готовится исходная оценочная БД и индекс; это требуется один раз для данного образа и корпуса.", flush=True)
            self._activate(self.template, "baseline", template=True)
            self._compose(["exec", "-T", "domain", "python", "-m", "app.store"],
                          input_text=(self.root / "data/service_state.json").read_text(encoding="utf-8"))
            self._compose(["exec", "-T", "app", "python", "-m", "app.knowledge", "seed"],
                          input_text=(self.root / "data/knowledge.jsonl").read_text(encoding="utf-8"), timeout=900)
            metadata["role"] = "template"
            self._write_metadata(self.template, metadata)
            self._stop_runtime()
        metadata = self._assert_owned(self.template, template=True)
        if metadata.get("fingerprint") != fingerprint:
            raise StackError("Исходная оценочная БД не соответствует зафиксированному корпусу")
        empty = self._json_sql("SELECT json_build_object('dialogs',(SELECT count(*) FROM agent_dialogs),"
            "'requests',(SELECT count(*) FROM agent_requests),'memories',(SELECT count(*) FROM agent_memories),"
            "'proposals',(SELECT count(*) FROM agent_ticket_proposals),'writes',(SELECT count(*) FROM domain_ticket_operations));", self.template)
        if any(value != 0 for value in empty.values()):
            raise StackError("Шаблон оценки содержит результаты сценариев. Автоматическое удаление запрещено.")
        indexes = self._json_sql("SELECT COALESCE(json_agg(row_to_json(i)),'[]'::json) FROM "
            "(SELECT a.namespace,i.index_id,i.corpus_sha256,i.model_fingerprint,i.metadata FROM kb_active_index a "
            "JOIN kb_indexes i ON i.index_id=a.index_id) i;", self.template)
        raw_profile = json.loads((self.root / "config/ollama.json").read_text(encoding="utf-8"))
        profile = {key: raw_profile.get(key) for key in (
            "schema_version", "source", "model", "digest", "server_version", "num_ctx", "seed",
        )}
        hardware = {"system": platform.system(), "machine": platform.machine(), "platform": platform.platform()}
        if platform.system() == "Darwin":
            for option, key in (("hw.memsize", "memory_bytes"), ("machdep.cpu.brand_string", "cpu")):
                try:
                    value = self._command(["sysctl", "-n", option], timeout=5).strip()
                    hardware[key] = int(value) if key == "memory_bytes" else value
                except (StackError, ValueError):
                    hardware[key] = None
        self.manifest = {"format": "nimbus-evaluation-stack-v1", "project": self.project,
            "template_database": self.template, "template_fingerprint": fingerprint,
            "image_id": image, "image_tag": tag, "source_files": files,
            "model_volume": volume, "model_volume_read_only": True, "indexes": indexes,
            "model_profile": profile, "hardware": hardware, "base_url": self.base_url,
            "jaeger_url": self.jaeger_url}
        self.manifest = self.safe(self.manifest)
        self._prepared = True
        self.database = None
        return dict(self.manifest)

    def new_case(self, profile, label):
        self.prepare()
        profile = _profile(profile)
        if not isinstance(label, str) or not 1 <= len(label) <= 300 or "\x00" in label:
            raise StackError("Недопустимая подпись попытки")
        self._stop_runtime()
        self._assert_owned(self.template, template=True)
        name = "hw3_eval_case_" + uuid4().hex[:24]
        self._sql("CREATE DATABASE " + _identifier(name) + " TEMPLATE " + _identifier(self.template) + ";")
        self._write_metadata(name, {"project": self.project, "database": name, "role": "case",
            "template_database": self.template, "template_fingerprint": self.manifest["template_fingerprint"],
            "profile": profile, "label": label, "created_at": datetime.now(timezone.utc).isoformat()})
        self._activate(name, profile)
        return name

    def activate(self, database, profile):
        self.prepare()
        self._activate(database, profile)

    def restart_application(self):
        self._require_case()
        self._compose(["restart", "-t", "10", "app"], timeout=50)
        self._compose(["up", "-d", "--no-build", "--wait", "--wait-timeout", "90", "app"], timeout=120)

    def _require_case(self):
        self._locked()
        if not self._prepared or self.database is None:
            raise StackError("Сначала создайте отдельную базу попытки new_case")
        return self._assert_owned(self.database)

    def client_settings(self):
        self._require_case()
        return {"base_url": self.base_url, "jaeger_url": self.jaeger_url,
                "values": {name: self.values[name] for name in SECRET_KEYS}}

    def shutdown(self, delete_data=False):
        """Release only this evaluation project, without starting or seeding it.

        Compose treats modeldata as external, so --volumes removes evaldbdata
        only. The ordinary project's shared embedding volume stays untouched.
        """
        self._locked()
        if type(delete_data) is not bool:
            raise StackError("Некорректный режим остановки оценочного стенда")
        label = "label=com.docker.compose.project=" + self.project
        containers = self._command(["docker", "ps", "-a", "--filter", label, "--format", "{{.ID}}"])
        volumes = self._command(["docker", "volume", "ls", "--filter", label, "--format", "{{.Name}}"])
        if not containers.strip() and not volumes.strip():
            return {"project": self.project, "status": "absent", "data_deleted": False}
        if not self.env_path.is_file():
            raise StackError("Оценочные контейнеры или БД существуют, но config/eval.env отсутствует. "
                             "Восстановите этот локальный файл для остановки именно оценочного стенда.")
        # Existing file only: this does not generate credentials or create DBs.
        self._load_or_create_secrets()
        arguments = ["down"] + (["--volumes"] if delete_data else [])
        self._compose(arguments, timeout=90)
        self.database = None
        self._prepared = False
        return {"project": self.project, "status": "removed" if delete_data else "stopped",
                "data_deleted": delete_data, "external_model_volume_deleted": False}

    def run_app(self, module, args=None, input_text=None):
        self._require_case()
        args = [] if args is None else list(args)
        allowed = {"app.memory": (("rebuild",), ("status",)),
                   "app.knowledge": (("seed",), ("status",)),
                   "app.embeddings": (("verify",),)}
        if module not in allowed or tuple(args) not in allowed[module]:
            raise StackError("Эта команда не входит в операции учебной проверки")
        if input_text is not None and (not isinstance(input_text, str) or len(input_text.encode()) > 4 * 1024 * 1024):
            raise StackError("Некорректные входные данные учебной проверки")
        result = self._compose(["exec", "-T", "app", "python", "-m", module, *args],
                               input_text=input_text, timeout=900)
        return self.safe(result)

    def seed_knowledge(self, raw):
        return self.run_app("app.knowledge", ["seed"], raw)

    def state(self, database=None):
        self._locked()
        database = database or self.database
        if database is None:
            raise StackError("Оценочная база ещё не выбрана")
        metadata = self._assert_owned(database)
        tables = {
            "dialogs": "SELECT * FROM agent_dialogs ORDER BY created_at,dialog_id",
            "messages": "SELECT * FROM agent_messages ORDER BY sequence",
            "requests": "SELECT * FROM agent_requests ORDER BY started_at,request_id",
            "memories": "SELECT * FROM agent_memories ORDER BY tenant_id,user_id,memory_key",
            "memory_owners": "SELECT * FROM agent_memory_owners ORDER BY tenant_id,user_id",
            "memory_vectors": "SELECT v.memory_id,v.version,v.model_fingerprint,md5(v.embedding::text) AS embedding_md5,"
                "m.version AS source_version,m.deleted AS source_deleted,m.user_id,m.tenant_id,m.memory_key "
                "FROM agent_memory_vectors v JOIN agent_memories m ON m.memory_id=v.memory_id ORDER BY v.memory_id",
            "proposals": "SELECT proposal_id,dialog_id,tenant_id,user_id,version,content_hash,service_id,subject,description,"
                "priority,state,origin_request_id,ticket_id,confirmed_at,last_error,created_at FROM agent_ticket_proposals "
                "ORDER BY created_at,version",
            "ticket_operations": "SELECT tenant_id,user_id,proposal_id,proposal_version,content_hash,ticket_id,created_at "
                "FROM domain_ticket_operations ORDER BY created_at,ticket_id",
            "domain_state": "SELECT kind,id,body FROM domain_state ORDER BY kind,id",
            "fault_counters": "SELECT name,remaining,triggered,details,armed_at,triggered_at FROM eval_faults ORDER BY name",
            "indexes": "SELECT * FROM kb_indexes ORDER BY created_at,index_id",
            "active_indexes": "SELECT * FROM kb_active_index ORDER BY namespace",
        }
        arguments = []
        for key, query in tables.items():
            arguments.extend([_literal(key), "COALESCE((SELECT json_agg(row_to_json(r)) FROM (" + query + ") r),'[]'::json)"])
        result = self._json_sql("SELECT json_build_object(" + ",".join(arguments) + ");", database)
        result.update(database=database, metadata=metadata)
        for key, kind in (("tickets", "tickets"), ("accounts", "accounts"), ("statuses", "service_statuses"), ("identities", "identities")):
            result[key] = [item["body"] for item in result["domain_state"] if item["kind"] == kind]
        result["counts"] = {key: len(value) for key, value in result.items() if isinstance(value, list)}
        return self.safe(result)

    def enable_fault(self, fault_type, **parameters):
        self._require_case()
        if fault_type not in ("lost_write_response_once", "stale_vector_memory"):
            raise StackError("Неизвестный управляемый сбой")
        if set(parameters) - {"user_id", "memory_key"}:
            raise StackError("Неизвестные параметры управляемого сбоя")
        if parameters.get("user_id") is not None and parameters["user_id"] not in USERS:
            raise StackError("Неизвестный учебный пользователь")
        if parameters.get("memory_key") is not None and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", parameters["memory_key"]):
            raise StackError("Некорректное имя факта")
        self._sql("INSERT INTO eval_faults(name,remaining,triggered,details) VALUES(" + _literal(fault_type)
            + ",1,0," + _literal(_canonical(parameters)) + "::jsonb) ON CONFLICT(name) DO UPDATE SET "
            "remaining=1,triggered=0,details=excluded.details,armed_at=clock_timestamp(),triggered_at=NULL;", self.database)
        return {"type": fault_type, "armed": True, "database": self.database}

    def capture_memory_vector(self, user_id, memory_key):
        self._require_case()
        if user_id not in USERS or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", memory_key):
            raise StackError("Некорректный владелец или имя факта")
        result = self._json_sql("SELECT row_to_json(r) FROM (SELECT m.memory_id,m.user_id,m.tenant_id,m.memory_key,"
            "v.version,v.model_fingerprint,v.embedding::text AS embedding FROM agent_memory_vectors v "
            "JOIN agent_memories m ON m.memory_id=v.memory_id WHERE m.user_id=" + _literal(user_id)
            + " AND m.memory_key=" + _literal(memory_key) + ") r;")
        if not isinstance(result, dict):
            raise StackError("Вектор сохранённого факта не найден")
        return result

    def restore_memory_vector(self, captured):
        self._require_case()
        try:
            identifier = str(UUID(captured["memory_id"]))
            user_id, key = captured["user_id"], captured["memory_key"]
            version, fingerprint = captured["version"], captured["model_fingerprint"]
            vector = json.loads(captured["embedding"])
            if (user_id not in USERS or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", key)
                    or type(version) is not int or version < 1 or not re.fullmatch(r"[0-9a-f]{64}", fingerprint)
                    or not isinstance(vector, list) or len(vector) != 384
                    or any(type(n) not in (int, float) or not math.isfinite(n) for n in vector)):
                raise ValueError("invalid snapshot")
        except (KeyError, TypeError, ValueError):
            raise StackError("Некорректный снимок вектора учебного сбоя") from None
        present = self._sql("SELECT count(*) FROM agent_memories WHERE memory_id=" + _literal(identifier)
            + "::uuid AND user_id=" + _literal(user_id) + " AND memory_key=" + _literal(key) + ";", self.database, readonly=True)
        if present != "1":
            raise StackError("Снимок вектора не принадлежит текущей оценочной базе")
        self._sql("INSERT INTO agent_memory_vectors(memory_id,version,model_fingerprint,embedding) VALUES("
            + _literal(identifier) + "::uuid," + str(version) + "," + _literal(fingerprint) + ","
            + _literal(_canonical(vector)) + "::vector) ON CONFLICT(memory_id) DO UPDATE SET "
            "version=excluded.version,model_fingerprint=excluded.model_fingerprint,embedding=excluded.embedding;", self.database)
        return {"memory_id": identifier, "restored_vector_version": version, "restored": True}

    def mark_stale_memory(self, user_id, memory_key):
        self._require_case()
        if user_id not in USERS or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}", memory_key):
            raise StackError("Некорректный владелец или имя факта")
        value = self._json_sql("SELECT row_to_json(r) FROM (SELECT m.memory_id,m.version AS source_version,"
            "m.deleted AS source_deleted,v.version AS vector_version FROM agent_memories m "
            "JOIN agent_memory_vectors v ON v.memory_id=m.memory_id WHERE m.user_id=" + _literal(user_id)
            + " AND m.memory_key=" + _literal(memory_key) + ") r;")
        if not isinstance(value, dict) or not (value["source_deleted"] or value["source_version"] != value["vector_version"]):
            raise StackError("Не удалось подтвердить отставший вектор: сбой не считается проведённым")
        changed = self._sql("UPDATE eval_faults SET remaining=0,triggered=triggered+1,triggered_at=clock_timestamp(),"
            "details=details || " + _literal(_canonical(value)) + "::jsonb WHERE name='stale_vector_memory' "
            "AND remaining>0 RETURNING name;", self.database)
        if changed != "stale_vector_memory":
            raise StackError("Сбой отставания индекса не был включён для этой попытки")
        return {"type": "stale_vector_memory", "triggered": True, **value}


def main(argv=None, *, root=None):
    parser = argparse.ArgumentParser(description="Остановить отдельный оценочный стенд NimbusDesk")
    actions = parser.add_subparsers(dest="command", required=True)
    actions.add_parser("down", help="Остановить контейнеры и сохранить оценочные БД")
    clean = actions.add_parser("clean", help="Удалить контейнеры и БД только оценочного проекта")
    clean.add_argument("--confirm-delete", action="store_true", required=True,
                       help="Явно подтвердить удаление всех оценочных БД этого проекта")
    args = parser.parse_args(argv)
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    try:
        with EvalStack(root) as stack:
            result = stack.shutdown(delete_data=args.command == "clean")
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except StackError as error:
        print("Ошибка оценочного стенда: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

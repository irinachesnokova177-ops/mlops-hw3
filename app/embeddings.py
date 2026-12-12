"""Локальные эмбеддинги E5: закреплённые ONNX-веса, CPU, без сетевых запросов API.

Явная загрузка: python -m app.embeddings download
Проверка файлов: python -m app.embeddings verify
Рабочие запросы читают только подготовленные локальные файлы.
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from http.client import HTTPException as HTTPTransportError
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EmbeddingError(RuntimeError):
    """Контролируемая ошибка локального кодировщика."""


class ModelUnavailable(EmbeddingError):
    pass


class EmbeddingBusy(EmbeddingError):
    pass


class InputTooLong(EmbeddingError):
    pass


@lru_cache(maxsize=1)
def _settings():
    try:
        settings = json.loads(
            Path(__file__).with_name("model_config.json").read_text(encoding="utf-8")
        )
        if settings["model_id"] != "intfloat/multilingual-e5-small":
            raise ValueError("model")
        if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
            raise ValueError("revision")
        if settings["dimensions"] != 384 or settings["max_tokens"] != 512:
            raise ValueError("shape")
        if settings["format"] != "onnx-fp32" or settings["pooling"] != "attention-mask-mean-l2-v1":
            raise ValueError("format")
        if settings["query_prefix"] != "query: " or settings["passage_prefix"] != "passage: ":
            raise ValueError("prefix")
        if not 1 <= settings["batch_size"] <= 8 or not 1 <= settings["threads"] <= 2:
            raise ValueError("resources")
        if not 0 < settings["lock_timeout_seconds"] <= 10:
            raise ValueError("lock timeout")
        if not 30 <= settings["download_timeout_seconds"] <= 1800:
            raise ValueError("download timeout")
        if not 1 <= settings["download_attempts"] <= 3:
            raise ValueError("attempts")
        expected_paths = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}
        if set(settings["files"]) != set(expected_paths):
            raise ValueError("files")
        for name, source in settings["files"].items():
            if source["remote_path"] != expected_paths[name]:
                raise ValueError("path")
            if not 0 < source["size"] < 600_000_000:
                raise ValueError("size")
            if not re.fullmatch(r"[0-9a-f]{64}", source["sha256"]):
                raise ValueError("checksum")
        if set(settings["runtime"]) != {"onnxruntime", "tokenizers", "numpy"}:
            raise ValueError("runtime")
        return settings
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ModelUnavailable("Некорректная конфигурация модели поиска") from error


def fingerprint():
    """Версия математического преобразования; пути и таймауты не меняют вектор."""
    settings = _settings()
    keys = (
        "model_id", "revision", "format", "dimensions", "max_tokens", "pooling",
        "query_prefix", "passage_prefix", "runtime", "files",
    )
    canonical = json.dumps(
        {key: settings[key] for key in keys}, sort_keys=True,
        ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def model_directory():
    return Path(os.environ.get("NIMBUS_MODEL_DIR", "/srv/models/e5-small"))


def _checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_valid(path, metadata, *, verify_hash):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != metadata["size"]:
        return False
    return not verify_hash or _checksum(path) == metadata["sha256"]


def verify_files():
    """Проверить размеры и SHA256 обоих файлов; сеть не используется."""
    directory = model_directory()
    try:
        for name, metadata in _settings()["files"].items():
            if not _file_valid(directory / name, metadata, verify_hash=True):
                raise ModelUnavailable(
                    "Модель поиска отсутствует или повреждена. Выполните make model."
                )
    except OSError as error:
        raise ModelUnavailable("Не удалось прочитать файлы модели поиска") from error
    return fingerprint()


def model_status():
    """Дешёвая проверка присутствия; полный SHA256 проверяется при первой загрузке."""
    settings = _settings()
    try:
        present = all(
            _file_valid(model_directory() / name, metadata, verify_hash=False)
            for name, metadata in settings["files"].items()
        )
    except OSError:
        present = False
    return {
        "model_id": settings["model_id"],
        "revision": settings["revision"],
        "fingerprint": fingerprint(),
        "dimensions": settings["dimensions"],
        "files_present": present,
        "loaded_in_process": _encoder is not None,
    }


def download():
    """Явная загрузка двух разрешённых файлов с проверкой до atomic replace."""
    settings = _settings()
    directory = model_directory()
    directory.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + settings["download_timeout_seconds"]
    for name, metadata in settings["files"].items():
        destination = directory / name
        if _file_valid(destination, metadata, verify_hash=True):
            print("Файл уже проверен:", name, flush=True)
            continue
        if destination.is_symlink():
            raise ModelUnavailable("Путь файла модели не должен быть символической ссылкой")
        url = (
            "https://huggingface.co/" + settings["model_id"] + "/resolve/"
            + settings["revision"] + "/" + metadata["remote_path"]
        )
        completed = False
        for attempt in range(1, settings["download_attempts"] + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            temporary = None
            try:
                print(
                    "Загрузка:", name, f"({metadata['size'] / 1_000_000:.1f} MB),",
                    "попытка", attempt, flush=True,
                )
                request = Request(url, headers={"User-Agent": "NimbusDesk-HW3/step10"})
                with urlopen(request, timeout=min(30, remaining)) as response:
                    if not response.geturl().startswith("https://"):
                        raise ModelUnavailable("Источник модели должен использовать HTTPS")
                    if response.status != 200:
                        raise ModelUnavailable("Источник модели вернул неожиданный ответ")
                    digest = hashlib.sha256()
                    received = 0
                    next_progress = 64 * 1024 * 1024
                    with tempfile.NamedTemporaryFile(
                        mode="wb", dir=directory, prefix=name + ".download-", delete=False,
                    ) as output:
                        temporary = Path(output.name)
                        while True:
                            if time.monotonic() >= deadline:
                                raise TimeoutError("Общий срок загрузки истёк")
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            received += len(block)
                            if received > metadata["size"]:
                                raise ModelUnavailable("Размер загружаемой модели не совпадает")
                            output.write(block)
                            digest.update(block)
                            if received >= next_progress:
                                print(name + ":", f"{received / 1_000_000:.0f} MB", flush=True)
                                next_progress += 64 * 1024 * 1024
                        output.flush()
                        os.fsync(output.fileno())
                    if received != metadata["size"] or digest.hexdigest() != metadata["sha256"]:
                        raise ModelUnavailable("Проверка размера или SHA256 модели не пройдена")
                    os.chmod(temporary, 0o644)
                    os.replace(temporary, destination)
                    completed = True
                    print("SHA256 подтверждён:", name, flush=True)
                    break
            except (OSError, URLError, HTTPError, HTTPTransportError, ModelUnavailable) as error:
                # Не выводим подписанные CDN URL или произвольные сетевые сообщения.
                detail = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
                print("Загрузка не завершена:", name, "—", detail, flush=True)
            finally:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
        if not completed:
            raise ModelUnavailable(
                "Не удалось загрузить модель за ограниченное число попыток. "
                "Проверьте сеть и повторите make model."
            )
    verify_files()
    print("OK: модель поиска загружена и проверена.", flush=True)
    print("Версия эмбеддингов:", fingerprint(), flush=True)


class Encoder:
    def __init__(self):
        settings = _settings()
        verify_files()
        try:
            import numpy as np
            import onnxruntime as ort
            import tokenizers
        except ImportError as error:
            raise ModelUnavailable("Не установлены зависимости модели поиска; выполните make up") from error
        for name, module in (("numpy", np), ("onnxruntime", ort), ("tokenizers", tokenizers)):
            if module.__version__ != settings["runtime"][name]:
                raise ModelUnavailable("Версии библиотек поиска отличаются от закреплённых")
        self.settings = settings
        self.np = np
        self.lock = threading.Lock()
        directory = model_directory()
        try:
            self.tokenizer = tokenizers.Tokenizer.from_file(str(directory / "tokenizer.json"))
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
            self.padding_id = self.tokenizer.token_to_id("<pad>")
            if self.padding_id is None:
                raise ValueError("padding token")
            options = ort.SessionOptions()
            options.intra_op_num_threads = settings["threads"]
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.session = ort.InferenceSession(
                str(directory / "model.onnx"), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self.input_names = {item.name for item in self.session.get_inputs()}
            if not {"input_ids", "attention_mask"}.issubset(self.input_names):
                raise ValueError("model inputs")
            if not self.input_names.issubset({"input_ids", "attention_mask", "token_type_ids"}):
                raise ValueError("unexpected model inputs")
            outputs = [item.name for item in self.session.get_outputs()]
            self.output_name = "last_hidden_state" if "last_hidden_state" in outputs else outputs[0]
        except Exception as error:
            raise ModelUnavailable("Не удалось открыть локальную модель поиска") from error

    @contextmanager
    def _locked(self):
        if not self.lock.acquire(timeout=self.settings["lock_timeout_seconds"]):
            raise EmbeddingBusy("Кодировщик занят. Повторите запрос позже.")
        try:
            yield
        finally:
            self.lock.release()

    def _prefixed(self, text, kind):
        if kind not in ("query", "passage"):
            raise EmbeddingError("Неизвестный тип текста для эмбеддинга")
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError("Текст для эмбеддинга должен быть непустой строкой")
        return self.settings[kind + "_prefix"] + text

    def token_count(self, text, kind="passage"):
        with self._locked():
            return len(self.tokenizer.encode(self._prefixed(text, kind)).ids)

    def text_token_offsets(self, text):
        with self._locked():
            return self.tokenizer.encode(text, add_special_tokens=False).offsets

    def _batch(self, texts, kind):
        np = self.np
        encodings = [self.tokenizer.encode(self._prefixed(text, kind)) for text in texts]
        if any(len(encoding.ids) > self.settings["max_tokens"] for encoding in encodings):
            raise InputTooLong("Текст превышает 512 токенов; уменьшите запрос или фрагмент")
        length = max(len(encoding.ids) for encoding in encodings)
        input_ids = np.full((len(texts), length), self.padding_id, dtype=np.int64)
        attention = np.zeros_like(input_ids)
        token_types = np.zeros_like(input_ids)
        for index, encoding in enumerate(encodings):
            count = len(encoding.ids)
            input_ids[index, :count] = encoding.ids
            attention[index, :count] = 1
            token_types[index, :count] = encoding.type_ids
        candidates = {
            "input_ids": input_ids, "attention_mask": attention,
            "token_type_ids": token_types,
        }
        feed = {name: candidates[name] for name in self.input_names}
        try:
            hidden = self.session.run([self.output_name], feed)[0]
        except Exception as error:
            raise EmbeddingError("Ошибка вычисления локальных эмбеддингов") from error
        expected = (len(texts), length, self.settings["dimensions"])
        if hidden.shape != expected:
            raise EmbeddingError("Неожиданный размер выхода модели поиска")
        weights = attention[:, :, None].astype(np.float32)
        pooled = (hidden.astype(np.float32) * weights).sum(axis=1) / weights.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(pooled).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise EmbeddingError("Модель поиска вернула некорректный вектор")
        return (pooled / norms).tolist()

    def embed_query(self, text):
        with self._locked():
            return self._batch([text], "query")[0]

    def embed_passages(self, texts):
        if not isinstance(texts, list):
            raise EmbeddingError("Фрагменты должны быть переданы списком")
        result = []
        size = self.settings["batch_size"]
        # Блокировка действует на один ограниченный пакет; другие запросы могут
        # выполняться между пакетами индексации. Порядок результатов сохраняется.
        for start in range(0, len(texts), size):
            with self._locked():
                result.extend(self._batch(texts[start:start + size], "passage"))
        return result


_encoder = None
_load_lock = threading.Lock()


def get_encoder():
    global _encoder
    if _encoder is not None:
        return _encoder
    if not _load_lock.acquire(timeout=_settings()["lock_timeout_seconds"]):
        raise EmbeddingBusy("Модель поиска загружается. Повторите запрос позже.")
    try:
        if _encoder is None:
            _encoder = Encoder()
        return _encoder
    finally:
        _load_lock.release()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("download", "verify"):
        print("Использование: python -m app.embeddings download|verify", file=sys.stderr)
        return 2
    try:
        if sys.argv[1] == "download":
            download()
        else:
            print("OK: SHA256 обоих файлов подтверждён.", verify_files())
        return 0
    except (EmbeddingError, OSError) as error:
        message = str(error) if isinstance(error, EmbeddingError) else "Нет доступа к каталогу модели"
        print("Ошибка:", message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

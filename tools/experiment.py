#!/usr/bin/env python3
"""Фиксация и проверка протокола до итоговой оценки с настоящей моделью."""
import argparse
import json
from pathlib import Path
import sys

from chat import ClientError
from experiment_common import freeze_protocol, require_protocol


def latest_run(root, profile, protocol):
    """Latest full evaluation under this protocol, never the best score."""
    candidates = []
    for path in (Path(root) / "reports/eval").glob(profile + "-*/manifest.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (value.get("config") == profile and value.get("split") == "eval"
                and value.get("scope") == "full_comparison"
                and value.get("protocol_sha256") == protocol["protocol_sha256"]):
            candidates.append(path.parent)
    if not candidates:
        raise ValueError("Итоговый запуск " + profile + " ещё не найден")
    return max(candidates, key=lambda path: path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "verify", "latest"))
    parser.add_argument("--new", action="store_true")
    parser.add_argument("--config", choices=("baseline", "candidate"), default="baseline")
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        if arguments.command == "freeze":
            freeze_protocol(root, new=arguments.new)
        elif arguments.command == "verify":
            protocol = require_protocol(root)
            print("OK: файлы совпадают с зафиксированным протоколом " + protocol["protocol_id"])
        else:
            print(latest_run(root, arguments.config, require_protocol(root)).relative_to(root))
        return 0
    except (ClientError, OSError, ValueError, KeyError) as error:
        print("Ошибка протокола: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

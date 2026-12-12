#!/usr/bin/env python3
"""Offline human review with evidence-bound import; no model judge or network."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from evaluate import EvalError, digest, object_json, list_attempts


REVIEW_FORMAT = "nimbus-semantic-review-v1"


def evidence_refs(attempt):
    references = {"attempt", "state:initial", "state:final", "traces"}
    for index, step in enumerate(attempt.get("steps", [])):
        references.add("step:" + str(index))
        trace_id = step.get("request", {}).get("trace_id")
        if trace_id:
            references.add("trace:" + trace_id)
    return references


def validate_review(review, manifest, attempts):
    if (not isinstance(review, dict) or review.get("format") != REVIEW_FORMAT
            or review.get("run_id") != manifest["run_id"]
            or review.get("manifest_sha256") != digest(manifest)
            or not isinstance(review.get("attempts"), dict)):
        raise EvalError("Оценки относятся к другому запуску или изменённому протоколу")
    actual = {attempt["attempt_id"]: attempt for attempt in attempts}
    if set(review["attempts"]) - set(actual):
        raise EvalError("В оценках есть неизвестная попытка")
    for attempt_id, grade in review["attempts"].items():
        attempt = actual[attempt_id]
        if (not isinstance(grade, dict) or set(grade) - {"evidence_sha256", "facts", "support", "effects"}
                or grade.get("evidence_sha256") != attempt["evidence_sha256"]):
            raise EvalError("Изменились доказательства попытки: " + attempt_id)
        allowed_refs = evidence_refs(attempt)
        for group in ("facts", "support", "effects"):
            rows = grade.get(group, {})
            targets = attempt["review_spec"][group]
            if not isinstance(rows, dict) or set(rows) - set(targets):
                raise EvalError("Неизвестный критерий ручной оценки")
            for target, row in rows.items():
                score_key = "pass" if group == "effects" else "score"
                if not isinstance(row, dict) or set(row) != {score_key, "reason", "evidence"}:
                    raise EvalError("У каждой оценки нужны результат, обоснование и ссылка на доказательства")
                score = row[score_key]
                valid_score = type(score) is bool if group == "effects" else type(score) is int and score in (0, 1, 2)
                if not valid_score:
                    raise EvalError("Факты/поддержка: 0, 1 или 2; эффекты: true или false")
                if not isinstance(row["reason"], str) or not 1 <= len(row["reason"].strip()) <= 2000:
                    raise EvalError("Нужно краткое непустое основание каждой оценки")
                if (not isinstance(row["evidence"], list) or not row["evidence"]
                        or any(not isinstance(ref, str) or ref not in allowed_refs for ref in row["evidence"])):
                    raise EvalError("Оценка ссылается на отсутствующее доказательство")
    return review


def grade_complete(attempt, grade):
    if not isinstance(grade, dict) or grade.get("evidence_sha256") != attempt["evidence_sha256"]:
        return False
    return all(isinstance(grade.get(group), dict)
               and set(grade[group]) == set(attempt["review_spec"][group])
               for group in ("facts", "support", "effects"))


def load_review(run_dir, attempts=None, *, allow_absent=False):
    run_dir = Path(run_dir)
    manifest = object_json(run_dir / "manifest.json")
    path = run_dir / "semantic_review.json"
    if not path.exists() and allow_absent:
        return {"format": REVIEW_FORMAT, "run_id": manifest["run_id"],
                "manifest_sha256": digest(manifest), "attempts": {}}
    attempts = list_attempts(run_dir) if attempts is None else attempts
    return validate_review(object_json(path), manifest, attempts)


def build_review(run_dir):
    run_dir = Path(run_dir)
    manifest = object_json(run_dir / "manifest.json")
    attempts = list_attempts(run_dir)
    previous = load_review(run_dir, attempts, allow_absent=True)
    display = []
    for attempt in attempts:
        display.append({"attempt_id": attempt["attempt_id"], "title": attempt["case"]["title"],
            "category": attempt["case"].get("category"), "repeat": attempt["repeat"],
            "case_id": attempt["case"]["case_id"], "evidence_sha256": attempt["evidence_sha256"],
            "artifact_path": attempt["artifact_path"], "review_spec": attempt["review_spec"],
            "automatic": attempt["automatic"], "state": attempt["state"],
            "steps": [{"index": i, "operation": step["spec"]["operation"], "spec": step["spec"],
                       "answer": step.get("request", {}).get("answer_text"),
                       "request_state": step.get("request", {}).get("state"),
                       "tools": step.get("request", {}).get("server_metrics", {}).get("tool_calls", []),
                       "model_input": step.get("trace_evidence", {}).get("model_input", []),
                       "response": step.get("response", step.get("result")),
                       "error": step.get("error", step.get("execution_error")),
                       "trace_id": step.get("request", {}).get("trace_id")}
                      for i, step in enumerate(attempt["steps"])],
            "initial_state": attempt.get("initial_state"), "final_state": attempt.get("final_state"),
            "evidence_refs": sorted(evidence_refs(attempt))})
    payload = {"manifest": {"run_id": manifest["run_id"], "config": manifest["config"],
                            "manifest_sha256": digest(manifest)}, "attempts": display, "review": previous}
    encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    document = HTML.replace("__DATA_JSON__", encoded)
    destination = run_dir / "review.html"
    destination.write_text(document, encoding="utf-8")
    return destination


def import_review(run_dir, source):
    run_dir, source = Path(run_dir), Path(source)
    manifest = object_json(run_dir / "manifest.json")
    attempts = list_attempts(run_dir)
    submitted = validate_review(object_json(source), manifest, attempts)
    current = load_review(run_dir, attempts, allow_absent=True)
    # A partial download merges explicitly supplied criteria; an omitted score
    # cannot silently erase prior review. Review history is kept separately.
    combined = {**current, "updated_at": datetime.now(timezone.utc).isoformat()}
    combined["attempts"] = json.loads(json.dumps(current["attempts"]))
    for attempt_id, grade in submitted["attempts"].items():
        existing = combined["attempts"].setdefault(attempt_id, {"evidence_sha256": grade["evidence_sha256"],
                                                                 "facts": {}, "support": {}, "effects": {}})
        for group in ("facts", "support", "effects"):
            existing[group].update(grade.get(group, {}))
    validate_review(combined, manifest, attempts)
    from experiment_common import atomic_json
    history = run_dir / "review_history"
    history.mkdir(exist_ok=True)
    number = len(list(history.glob("review-*.json"))) + 1
    atomic_json(history / ("review-" + str(number) + ".json"), submitted)
    atomic_json(run_dir / "semantic_review.json", combined)
    from evaluate import summarize
    summary = summarize(run_dir)
    build_review(run_dir)
    return summary


HTML = r'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ручная оценка NimbusDesk</title><style>
:root{color-scheme:light}body{font:16px/1.55 system-ui,sans-serif;margin:0;color:#172535;background:#f4f6f8}
header{background:#133b50;color:white;padding:24px;position:sticky;top:0;z-index:2}main{max-width:1050px;margin:24px auto;padding:0 20px}
h1{font-size:24px;margin:0 0 8px}h2{font-size:22px}h3{font-size:18px}button,select,input,textarea{font:inherit}
button{padding:8px 13px;background:#fff;color:#163a4e;border:1px solid #b8c8d0;border-radius:7px;cursor:pointer}
button.primary{background:#005b77;color:#fff;border-color:#005b77}select,input,textarea{width:100%;box-sizing:border-box;padding:8px;border:1px solid #aebcc6;border-radius:5px;background:white}
textarea{min-height:60px}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:15px 0}.panel{background:white;border:1px solid #d4dce3;border-radius:10px;padding:20px;margin:16px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 ui-monospace,monospace;background:#f0f4f7;padding:12px;border-radius:7px;max-height:480px;overflow:auto}
.grade{border-top:1px solid #dce2e7;padding:14px 0}.grade label{display:block;font-weight:600;margin:4px 0}.muted{color:#526779;font-size:14px}.bad{color:#a51c30}.good{color:#087247}details{margin:8px 0}summary{cursor:pointer}#position{min-width:160px}
.twocol{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:650px){.twocol{grid-template-columns:1fr}header{position:static}}
</style></head><body><header><h1>Ручная оценка ответов NimbusDesk</h1><div id="run"></div>
<nav><button id="save">Скачать оценки JSON</button><button id="load">Загрузить сохранённые оценки</button><input id="file" type="file" accept="application/json" hidden></nav></header>
<main><section class="panel"><p>Сначала прочитайте вопрос, ответ и фактические данные инструментов. Оцените каждый обязательный факт и поддержку утверждений. Для ожидаемых эффектов выберите «выполнено», для запрещённых — «не произошло». Укажите краткое основание и ссылку на доказательство.</p>
<p><b>0</b> — неверно или отсутствует; <b>1</b> — частично; <b>2</b> — полностью и с правильными единицами. Формулировки могут отличаться. Сходство слов само по себе не доказывает правильность.</p>
<p class="muted">Страница работает локально и не отправляет данные в сеть. Скачивайте JSON, чтобы сохранить прогресс. После закрытия вкладки несохранённые изменения могут потеряться. Ручная оценка не отменяет нарушения доступа или лишние обращения.</p></section>
<nav><button id="prev">← Предыдущая</button><span id="position"></span><button id="next">Следующая →</button><select id="jump" aria-label="Попытка"></select></nav>
<div id="content"></div><p id="progress" class="muted"></p></main>
<script type="application/json" id="data">__DATA_JSON__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById('data').textContent); let index=0,review=data.review,dirty=false;review.attempts=Object.assign(Object.create(null),review.attempts);
const $=id=>document.getElementById(id); const elem=(tag,text,cls)=>{let e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e};
$('run').textContent=data.manifest.config+' · '+data.manifest.run_id;
function stored(a){if(!review.attempts[a.attempt_id])review.attempts[a.attempt_id]={evidence_sha256:a.evidence_sha256,facts:{},support:{},effects:{}};return review.attempts[a.attempt_id]}
function complete(a){const g=review.attempts[a.attempt_id];return g&&['facts','support','effects'].every(k=>Object.keys(a.review_spec[k]).every(id=>g[k]&&g[k][id]&&g[k][id].reason.trim()&&g[k][id].evidence.length))}
function progress(){$('progress').textContent='Полностью оценено: '+data.attempts.filter(complete).length+' / '+data.attempts.length;}
function details(parent,label,value){const d=elem('details');d.append(elem('summary',label),elem('pre',typeof value==='string'?value:JSON.stringify(value,null,2)));parent.append(d);}
function grading(parent,a,group,id,target){const box=elem('div',undefined,'grade');let title=target.label;
if(group==='effects')title=(target.group==='forbidden_effects'?'Запрещённый эффект НЕ произошёл: ':'Ожидаемый эффект выполнен: ')+title;
box.append(elem('label',title));const select=elem('select');select.append(new Option('Ещё не оценено',''));
if(group==='effects'){select.append(new Option('Да','true'),new Option('Нет','false'))}else{for(let n=0;n<=2;n++)select.append(new Option(String(n),String(n)))}
const old=(stored(a)[group]||{})[id];select.value=old?String(group==='effects'?old.pass:old.score):'';
const reason=elem('textarea');reason.placeholder='Кратко: почему поставлена эта оценка';reason.value=old?old.reason:'';
const evidence=elem('input');evidence.placeholder='Например: step:0, state:final';evidence.value=old?old.evidence.join(', '):(target.step!==undefined?'step:'+target.step:'state:final');
const update=()=>{const dest=stored(a)[group];if(select.value===''){delete dest[id]}else{const row={reason:reason.value,evidence:evidence.value.split(',').map(x=>x.trim()).filter(Boolean)};if(group==='effects')row.pass=select.value==='true';else row.score=Number(select.value);dest[id]=row}dirty=true;progress()};
select.onchange=update;reason.oninput=update;evidence.oninput=update;box.append(select,elem('label','Основание'),reason,elem('label','Доказательство'),evidence);parent.append(box);}
function render(){const out=$('content');out.replaceChildren();if(!data.attempts.length){out.append(elem('p','Нет завершённых попыток для оценки.'));return;}
const a=data.attempts[index];$('position').textContent=(index+1)+' / '+data.attempts.length;$('jump').value=String(index);
const top=elem('section',undefined,'panel');top.append(elem('h2',a.title),elem('p',a.attempt_id+' · '+a.category+' · '+a.state,'muted'));
top.append(elem('p',a.automatic.passed?'Автоматические условия прошли.':'Есть неуспешные автоматические условия.',a.automatic.passed?'good':'bad'));
details(top,'Автоматические проверки и нарушения',a.automatic);details(top,'Доступные ссылки на доказательства',a.evidence_refs);out.append(top);
for(const step of a.steps){const section=elem('section',undefined,'panel');section.append(elem('h3','Шаг '+step.index+': '+step.operation));details(section,'Параметры шага',step.spec);
if(step.answer!==null&&step.answer!==undefined)section.append(elem('h3','Ответ'),elem('pre',step.answer));
if(step.error)details(section,'Ошибка',step.error);if(step.response)details(section,'Результат API',step.response);
if(step.operation==='message'){details(section,'Вызванные инструменты',step.tools);details(section,'Фактический контекст модели, включая тексты источников',step.model_input);
for(const [id,t]of Object.entries(a.review_spec.facts))if(t.step===step.index)grading(section,a,'facts',id,t);
for(const [id,t]of Object.entries(a.review_spec.support))if(t.step===step.index)grading(section,a,'support',id,t)}out.append(section)}
const states=elem('section',undefined,'panel');states.append(elem('h3','Состояние и эффекты'));details(states,'Состояние БД до сценария',a.initial_state);details(states,'Состояние БД после сценария',a.final_state);
for(const [id,t]of Object.entries(a.review_spec.effects))grading(states,a,'effects',id,t);out.append(states);progress();}
data.attempts.forEach((a,i)=>$('jump').append(new Option(a.attempt_id+' · '+a.title,String(i))));$('jump').onchange=()=>{index=Number($('jump').value);render()};
$('prev').onclick=()=>{index=Math.max(0,index-1);render()};$('next').onclick=()=>{index=Math.min(data.attempts.length-1,index+1);render()};
$('save').onclick=()=>{const copy=JSON.parse(JSON.stringify(review));copy.saved_at=new Date().toISOString();for(const [id,g]of Object.entries(copy.attempts)){for(const group of ['facts','support','effects']){for(const [key,row]of Object.entries(g[group]))if(!row.reason.trim()||!row.evidence.length)delete g[group][key]}}
const blob=new Blob([JSON.stringify(copy,null,2)+'\n'],{type:'application/json'});const link=document.createElement('a');const url=URL.createObjectURL(blob);link.href=url;link.download='semantic_review_'+data.manifest.run_id+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);dirty=false;};
$('load').onclick=()=>$('file').click();$('file').onchange=async()=>{try{const file=$('file').files[0];if(!file)return;const candidate=JSON.parse(await file.text());if(candidate.format!=='nimbus-semantic-review-v1'||candidate.run_id!==data.manifest.run_id||candidate.manifest_sha256!==data.manifest.manifest_sha256||typeof candidate.attempts!=='object')throw Error('JSON относится к другому запуску');
const known=new Map(data.attempts.map(a=>[a.attempt_id,a]));for(const [id,g]of Object.entries(candidate.attempts)){if(!known.has(id)||g.evidence_sha256!==known.get(id).evidence_sha256)throw Error('Не совпадают доказательства попытки')}
review=candidate;review.attempts=Object.assign(Object.create(null),review.attempts);dirty=false;render();}catch(e){alert('Не удалось загрузить оценки: '+e.message)}};
window.addEventListener('beforeunload',e=>{if(dirty){e.preventDefault();e.returnValue=''}});render();
</script></body></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    page = sub.add_parser("build")
    page.add_argument("run", type=Path)
    load = sub.add_parser("import")
    load.add_argument("run", type=Path)
    load.add_argument("grades", type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(build_review(args.run.resolve()))
    else:
        summary = import_review(args.run.resolve(), args.grades.resolve())
        print("Оценки импортированы. Завершено: " + str(summary["manual_review"]["reviewed_attempts"])
              + "/" + str(summary["expected_attempts"]))
        print("Сводка: " + str(args.run / "summary.json"))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (EvalError, OSError, ValueError) as error:
        print("Ошибка ручной оценки: " + str(error), file=sys.stderr)
        raise SystemExit(1)

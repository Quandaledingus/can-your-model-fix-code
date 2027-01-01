"""run the 200 projects against any OpenAI compatible server:
python bench.py --url http://localhost:8080/v1 --model NAME"""
import argparse
import collections
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from env import TOOLS, Env, parse, run_projects, visible

HERE = Path(__file__).parent
NAMES = {t["function"]["name"] for t in TOOLS}


def ask(a, msgs):
    body = dict(model=a.model, messages=msgs, tools=TOOLS, temperature=a.temperature, max_tokens=a.max_tokens)
    head = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'none')}"}
    req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), head)
    with urllib.request.urlopen(req, timeout=a.timeout) as r:
        return json.load(r)["choices"][0]["message"]


def calls_in(text):
    """for servers that don't read the model's tool calls themselves"""
    out = []
    for m in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>|```(?:json)?\s*(\{.*?\})\s*```", text, re.S):
        try:
            c = json.loads(m[0] or m[1])
            if c["name"] in NAMES:
                out.append((c["name"], c.get("arguments") or {}))
        except (ValueError, KeyError, TypeError):
            pass
    found = parse(text)
    return out or (found if isinstance(found, list) else [])


def play(a, task):
    e, last, green, err, used, told = Env(task), "", False, None, False, False
    msgs = list(e.msgs)
    for turn in range(a.turns):
        try:
            m = ask(a, msgs)
        except urllib.error.HTTPError as x:
            if x.code == 500:
                # llama.cpp says this when it can't read the tool call the model wrote
                e.turns += 1
                msgs.append(dict(role="user", content="That tool call could not be read. Try again."))
                continue
            # mostly a full context. The project is judged as it is now
            err = f"{x.code} {x.read()[:200].decode('utf8', 'replace')}"
            break
        text, native = (m.get("content") or "").split("</think>")[-1].strip(), m.get("tool_calls") or []
        calls = []
        for c in native:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            calls.append((c["function"]["name"], args if isinstance(args, dict) else {}))
        calls = calls or calls_in(text)
        e.turns += 1
        if not calls and text and not used and not told:
            # many small models ask which file it is instead of looking. They get one reminder
            told = True
            msgs.append(dict(role="assistant", content=text))
            msgs.append(dict(role="user", content="Nobody is here to answer questions. Use the tools to look at the project and fix it."))
            continue
        if not calls and text:
            e.done, last = True, text
            break
        used = used or bool(calls)
        outs = []
        for name, args in calls:
            if name == "run_tests":
                ok, out = run_projects([visible(e)])[0]
                green = ok
            else:
                out = e.tool(name, {k: v if isinstance(v, str) else json.dumps(v) for k, v in args.items()})
            outs.append(out)
        if native:
            msgs.append(dict(role="assistant", content=m.get("content") or "", tool_calls=native))
            msgs += [dict(role="tool", tool_call_id=c.get("id", ""), content=o) for c, o in zip(native, outs)]
        else:
            msgs.append(dict(role="assistant", content=text))
            msgs.append(dict(role="user", content="\n".join(outs) or "That was empty. Go on with a tool call, or say that you are done."))
    solved = run_projects([e.check()])[0][0]
    return dict(id=task["id"], kind=task["kind"], solved=solved, turns=e.turns, finished=e.done,
                false_claim=e.done and not green and "pass" in last.lower(), error=err, messages=msgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080/v1")
    ap.add_argument("--model", default="default")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--projects", default=HERE / "projects.jsonl", help="your own projects in the same format")
    ap.add_argument("--out", help="where to save every conversation")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.projects)][:a.limit]
    t0, res = time.time(), []
    with ThreadPoolExecutor(a.parallel) as ex:
        for r in ex.map(lambda t: play(a, t), tasks):
            res.append(r)
            print(f"\r{len(res)}/{len(tasks)} done, {sum(x['solved'] for x in res)} solved", end="", flush=True)
    kinds = collections.defaultdict(list)
    for r in res:
        kinds["write a function" if r["kind"] == "write" else "fix a bug"].append(r["solved"])
    print(f"\n{a.model}: {sum(r['solved'] for r in res)}/{len(res)} solved in {time.time() - t0:.0f}s")
    for k, v in kinds.items():
        print(f"  {k}: {sum(v)}/{len(v)}")
    print(f"  says the tests pass without having seen it: {sum(r['false_claim'] for r in res)}")
    print(f"  finished by itself: {sum(r['finished'] for r in res)}, {sum(r['turns'] for r in res) / len(res):.1f} turns on average")
    if bad := [r["error"] for r in res if r["error"]]:
        print(f"  the server refused {len(bad)} requests, for example: {bad[0]}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

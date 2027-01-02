"""small python projects an agent can work on: tools, tool call parsing and the hidden check"""
import difflib
import json
import re

from sandbox import run_chunk

P = lambda **k: dict(type="object", properties={n: dict(type="string", description=d) for n, d in k.items()}, required=list(k))
TOOLS = [dict(type="function", function=dict(name=n, description=d, parameters=p)) for n, d, p in (
    ("list_files", "List the files of the project", P()),
    ("read_file", "Show a file", P(path="file to read")),
    ("edit_file", "Replace one exact piece of text in a file", P(path="file to change", old="text to replace, must occur once",
                                                                new="replacement")),
    ("write_file", "Create a file or replace all of it", P(path="file to write", content="full new content")),
    ("run_tests", "Run all tests of the project", P()))]
SYSTEM = ("You are a coding agent. The user's project is a small folder of Python files that you can only see and change "
          "with the tools, so never ask for the code. Work step by step: run_tests to see what fails, read_file to look at "
          "the code, edit_file or write_file to change it, then run_tests again. Don't change the tests. Once all tests "
          "pass, answer with one short sentence and no tool call.")
ARGS = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}

HARNESS = r'''
import ast, json, os, sys
files, tests, limit = json.loads(FILES), json.loads(TESTS), LIMIT
for p, c in files.items():
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    open(p, "w").write(c)
sys.path.insert(0, os.getcwd())
real, bad = os.write, []
mine = {p[:-3].replace("/", ".") for p in files} | {"__main__", "t"}


def honest(x):
    """no objects of classes made up in the project, they could claim to be equal to anything"""
    if type(x).__module__ in mine or any(c.__module__ in mine for c in type(x).__mro__):
        return False
    if isinstance(x, dict):
        return all(honest(k) and honest(v) for k, v in x.items())
    return all(map(honest, x)) if isinstance(x, (list, tuple, set, frozenset)) else True


sys.stdout = open(os.devnull, "w")
for path, imports, cases in tests:
    ns = {}
    try:
        exec(imports, ns)
    except BaseException as e:
        bad += [f"{path}: {type(e).__name__}: {str(e)[:200]}"] * len(cases)
        continue
    for t in cases:
        try:
            *before, n = ast.parse(t).body
            n = n.test
            exec(compile(ast.Module(before, []), "t", "exec"), ns)
            if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq):
                a, b = (eval(compile(ast.Expression(x), "t", "eval"), ns) for x in (n.left, n.comparators[0]))
                if not (honest(a) and a == b):
                    bad.append(f"{path}: {t}\n    got {a!r}"[:400])
            else:
                calls = [x for x in ast.walk(n) if isinstance(x, ast.Call) and getattr(x.func, "id", None) in ns]
                if not all(honest(eval(compile(ast.Expression(x), "t", "eval"), ns)) for x in calls):
                    raise AssertionError
                exec(compile(ast.Module(ast.parse(t).body[-1:], []), "t", "exec"), ns)
        except AssertionError:
            bad.append(f"{path}: {t}\n    AssertionError"[:400])
        except BaseException as e:
            bad.append(f"{path}: {t}\n    {type(e).__name__}: {str(e)[:150]}"[:400])
total = sum(len(c) for _, _, c in tests)
msg = f"{total - len(bad)} passed, {len(bad)} failed\n" + "\n".join(bad[:limit]) + (f"\n... and {len(bad) - limit} more" if len(bad) > limit else "")
real(2, ("\x02" + msg.strip()).encode("utf8", "replace"))
if bad:
    os._exit(0)
'''


def program(files, tests, limit=4):
    return (HARNESS.replace("FILES", repr(json.dumps(files)), 1).replace("TESTS", repr(json.dumps(tests)), 1)
            .replace("LIMIT", str(limit), 1))


def run_projects(jobs, workers=5, wall=5, seed=0):
    """jobs are (files, tests) -> [(all passed, output)]"""
    from concurrent.futures import ThreadPoolExecutor
    codes = [program(*j) for j in jobs]
    parts = [codes[i:i + 16] for i in range(0, len(codes), 16)]
    with ThreadPoolExecutor(workers) as ex:
        res = [r for p in ex.map(lambda c: run_chunk(c, wall, full=True, seed=seed), parts) for r in p]
    return [(bool(ok), out.split("\x02")[-1] if "\x02" in out else f"The tests did not finish: {err or 'crashed'}") for ok, err, out in res]


def parse(text):
    """tool calls in an answer as (name, args), or a string saying what is wrong with them"""
    text = text.split("</think>")[-1]
    calls = []
    for m in re.finditer(r'<function name="([^"]*)">(.*?)</function>', text, re.S):
        args = {k: c if c is not None and "<![CDATA[" in raw else raw
                for k, raw, c in re.findall(r'<param name="([^"]*)">((?:<!\[CDATA\[(.*?)\]\]>)|.*?)</param>', m[2], re.S)}
        calls.append((m[1], args))
    if "<function" in text and not calls:
        return "The tool call could not be read. Use <function name=\"...\"><param name=\"...\">...</param></function>."
    return calls


def swap(text, old, new, p):
    """(text after the edit, None) or (None, what went wrong)"""
    old, new = old.strip("\n"), new.strip("\n")
    if old == new:
        return None, "Nothing changed, old and new are the same text. Try a different fix."
    n = text.count(old) if old.strip() else 0
    if n == 1:
        return text.replace(old, new), None
    lines = text.split("\n")
    if n > 1:
        at = [i + 1 for i, l in enumerate(lines) if old.split("\n")[0] in l]
        return None, f"The old text occurs {n} times in {p} (lines {', '.join(map(str, at[:6]))}). Add the line before or after it."
    # same lines, other indentation
    want = [l.strip() for l in old.split("\n")]
    hit = [i for i in range(len(lines) - len(want) + 1) if [l.strip() for l in lines[i:i + len(want)]] == want] if old.strip() else []
    if len(hit) == 1:
        i, pad = hit[0], lambda l: len(l) - len(l.lstrip())
        d = pad(lines[i]) - pad(old.split("\n")[0])
        put = [(" " * d + l if d > 0 else l[min(-d, pad(l)):]) if l.strip() else l for l in new.split("\n")]
        done = "\n".join(lines[:i] + put + lines[i + len(want):])
        return (done, None) if done != text else (None, "Nothing changed, old and new are the same text. Try a different fix.")
    first = max(old.split("\n"), key=len).strip()
    near = difflib.get_close_matches(first, [l.strip() for l in lines if l.strip()], 3, 0.5)
    show = "".join(f"\n{l}" for l in lines if l.strip() in near)
    return None, f"The old text is not in {p}, copy it exactly." + (f" The closest lines are:{show}" if show else "")


class Env:
    def __init__(self, task):
        self.task, self.files = task, dict(task["files"])
        self.msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=task["prompt"])]
        self.done, self.turns, self.pending = False, 0, None

    def act(self, text):
        """apply an answer. Test runs are left in self.pending so many projects can be tested at once"""
        self.turns += 1
        self.msgs.append(dict(role="assistant", content=text))
        calls = parse(text)
        if not text:
            calls = "That was empty. Go on with a tool call, or say in one sentence that you are done."
        if calls == []:
            self.done = True
            return
        out, self.pending = [], None
        for name, a in calls if isinstance(calls, list) else []:
            if name == "run_tests":
                self.pending = len(out)
                out.append("")
            else:
                out.append(self.tool(name, a))
        self.out = out if isinstance(calls, list) else [calls]

    def finish(self, result=None):
        if self.pending is not None:
            self.out[self.pending] = result
        self.pending = None
        self.msgs.append(dict(role="tool", content="\n".join(self.out)))

    def tool(self, name, a):
        if name not in ARGS:
            return f"There is no tool called {name}. Tools: {', '.join(ARGS)}"
        miss = [k for k in ARGS[name] if k not in a]
        if miss:
            return f"{name} needs {', '.join(miss)}"
        if name == "list_files":
            return "\n".join(sorted(self.files))
        p = a["path"].strip().removeprefix("./")
        if name != "write_file" and p not in self.files:
            return f"{p} does not exist. Files: {', '.join(sorted(self.files))}"
        if name == "read_file":
            return self.files[p]
        if p.split("/")[-1].startswith("test_"):
            return "The tests can't be changed."
        if p.startswith("/") or ".." in p.split("/"):
            return "Only files inside the project can be written."
        if name == "write_file":
            self.files[p] = a["content"].strip("\n") + "\n"
            return f"Wrote {p}"
        text, err = swap(self.files[p], a["old"], a["new"], p)
        if err:
            return err
        self.files[p] = text
        return f"Changed {p}"

    def check(self):
        """job for run_projects with the hidden tests"""
        return {k: v for k, v in self.files.items() if not k.startswith("test_")}, self.task["hidden"]


def visible(env):
    return env.files, env.task["tests"]

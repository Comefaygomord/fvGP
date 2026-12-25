"""The benchmark of fvGP and gpCAM: your versions and the competitors, over dimensions and sizes. See README.md.

    python bench.py env main                              an environment with this checkout and ../gpCAM
    python bench.py env released --fvgp pypi --gpcam pypi    the versions on PyPI
    python bench.py env competitors --competitors         the other libraries
    python bench.py run --profile quick                   every environment, everything that is not measured yet
    python bench.py report                                results/report.html
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENVS = os.path.join(HERE, ".envs")
RESULTS = os.path.join(HERE, "results", "results.jsonl")
GPCAM = os.path.join(os.path.dirname(os.path.dirname(HERE)), "gpCAM")      # the checkout beside this one
SCHEMA = 1

# The forks carry no version tags, and gpCAM asks for a recent fvGP: these numbers only satisfy pip. What is
# recorded with the results is the commit.
PRETEND = {"fvgp": "4.11.99", "gpcam": "8.8.99"}
COMPETITORS = ["torch", "gpytorch", "botorch", "gpboost", "optuna", "catboost"]
TOOLS = ["scikit-learn", "matplotlib", "psutil"]

# Regression: (problems, numbers of points, noise levels, seeds). Optimization and mapping: the same, where the
# number of points is what may be measured after the 2 D + 2 starting points. Real data ignore the noise level.
# `timeout` is for one regression; a whole loop of optimization or mapping gets LOOP times as much.
LOOP = 5
PROFILES = {
    "quick": dict(timeout=60, regression=[
        ("forrester franke phases terrain airfoil hartmann6 friedman mix20", [200, 1000], [.1], 2),
        ("terrain mix5 california", [5000], [.1], 1)],
        optimization=[("branin", [20], [.05], 3), ("hartmann6", [30], [.05], 3)],
        mapping=[("wavy", [40], [.05], 2)]),
    "standard": dict(timeout=300, regression=[
        ("forrester chirp franke wavy phases terrain ishigami hartmann6 borehole friedman diabetes "
         "airfoil concrete wine powerplant california field2 field5 field10 mix5 mix10 mix20", [200, 1000, 5000], [.1], 2),
        ("franke phases hartmann6 friedman mix5", [200], [.01, .5], 2),
        ("terrain ishigami mix5 friedman", [20000, 100000], [.1], 1)],
        optimization=[("branin needle", [30], [.01, .2], 5), ("rosenbrock4 ackley5", [50], [.05], 5),
                      ("hartmann6 levy10", [60], [.05], 5)],
        mapping=[("franke wavy phases", [60], [.05], 3), ("ishigami", [80], [.05], 3),
                 ("hartmann6", [100], [.05], 3)]),
    "full": dict(timeout=1800, regression=[
        ("forrester chirp franke wavy phases terrain ishigami hartmann6 borehole friedman diabetes "
         "airfoil concrete wine powerplant california field1 field2 field3 field5 field10 field20 field50 mix1 mix2 mix3 mix5 mix10 mix20 mix50",
         [50, 200, 1000, 5000], [.1], 5),
        ("chirp franke phases ishigami hartmann6 friedman field5 mix5 mix20", [200, 1000], [.01, .5], 5),
        ("chirp terrain wavy phases ishigami field5 mix5 hartmann6 borehole friedman mix20",
         [20000, 50000, 100000], [.1], 3),
        ("wavy field2 mix5 friedman", [300000, 1000000], [.1], 2)],
        optimization=[("branin needle rosenbrock4 ackley5 hartmann6 levy10", [100], [.01, .2], 20)],
        mapping=[("franke wavy phases ishigami hartmann6", [100], [.05], 10)])}


# ---- Environments ------------------------------------------------------------------------------------------
def _python(name):
    return os.path.join(ENVS, name, "Scripts" if os.name == "nt" else "bin", "python" + (".exe" if os.name == "nt" else ""))


def _package(package, spec, folder):
    """What pip has to install for "pypi", "pypi==1.2.3", a folder (editable), or a branch or commit; and the commit.

    A commit is unpacked into `folder`: pip would clone the repository, and a clone of a local partial clone
    starts git processes without end.
    """
    if spec.startswith("pypi"): return [package + spec[4:]], None
    if os.path.isdir(spec): return ["-e", os.path.abspath(spec)], None
    repository = os.path.dirname(HERE) if package == "fvgp" else GPCAM
    if not os.path.isdir(repository): return [f"gpcam @ git+https://github.com/Comefaygomord/gpCAM@{spec}"], None
    git = ["git", "-C", repository]
    commit = subprocess.run([*git, "rev-parse", "--verify", "--quiet", spec + "^{commit}"],
                            capture_output=True, text=True).stdout.strip()
    if not commit: raise SystemExit(f"{spec!r} is neither a folder nor a commit of {repository} (git fetch first?)")
    source = os.path.join(folder, "src", package)
    shutil.rmtree(source, ignore_errors=True)
    os.makedirs(source)
    archive = os.path.join(folder, package + ".zip")
    subprocess.run([*git, "archive", "--format=zip", "-o", archive, commit], check=True)
    shutil.unpack_archive(archive, source)
    os.remove(archive)
    return ["--force-reinstall", "--no-deps", source], commit[:9]


def make_environment(a):
    if a.competitors and (a.fvgp or a.gpcam): raise SystemExit("--competitors goes without --fvgp and --gpcam")
    if not re.fullmatch(r"[\w.-]+", a.name): raise SystemExit("a name has letters, digits, '-', '_' and '.' only")
    python = _python(a.name)
    if not os.path.exists(python): subprocess.run([sys.executable, "-m", "venv", os.path.join(ENVS, a.name)], check=True)

    def install(packages, **environment):
        subprocess.run([python, "-m", "pip", "install", "--quiet", "--upgrade", *packages], check=True,
                       env={**os.environ, **environment})
    install(["pip", *TOOLS])
    commits = {}
    if a.competitors: install(COMPETITORS)
    else:
        for package, spec in (("fvgp", a.fvgp or os.path.dirname(HERE)),
                              ("gpcam", a.gpcam or (GPCAM if os.path.isdir(GPCAM) else "pypi"))):
            what, commit = _package(package, spec, os.path.join(ENVS, a.name))
            pretend = {"SETUPTOOLS_SCM_PRETEND_VERSION": PRETEND[package]}
            if commit:
                commits[package] = commit
                install([what[-1]], **pretend)      # with what it depends on
            install(what, **pretend)
    env = {"kind": "competitors" if a.competitors else "ours", "commits": commits}
    with open(os.path.join(ENVS, a.name, "bench.json"), "w") as f: json.dump(env, f)
    print(a.name, identify({**env, "python": python}))


# Runs in the environment: the version of each library, or the commit of a checkout and a mark for local changes.
_IDENTIFY = r"""
import hashlib, json, subprocess, sys
from importlib import metadata
from urllib.parse import urlparse
from urllib.request import url2pathname
out = {}
for name in ("fvgp gpcam numpy scipy scikit-learn torch gpytorch botorch gpboost optuna catboost").split():
    try: d = metadata.distribution(name)
    except metadata.PackageNotFoundError: continue
    out[name] = d.version
    url = json.loads(d.read_text("direct_url.json") or "{}")
    if "vcs_info" in url: out[name] = url["vcs_info"]["commit_id"][:9]
    elif "dir_info" in url:
        folder = url2pathname(urlparse(url["url"]).path)
        def git(*a): return subprocess.run(["git", "-C", folder, *a], capture_output=True).stdout
        # the last commit that changed the library: one that changes a test or this benchmark measures nothing new
        out[name] = git("log", "-1", "--format=%H", "--", name).decode().strip()[:9]
        changed = git("diff", "HEAD", "--", name) + git("ls-files", "-o", "--exclude-standard", "--", name)
        if changed: out[name] += "+" + hashlib.sha1(changed).hexdigest()[:6]
print(json.dumps(out))
"""


def identify(env):
    out = subprocess.run([env["python"], "-c", _IDENTIFY], check=True, capture_output=True, text=True).stdout
    return {**json.loads(out), **env.get("commits", {})}


def environments():
    """name -> kind, python and library versions of every environment that `env` finished."""
    out = {}
    for name in sorted(os.listdir(ENVS)) if os.path.isdir(ENVS) else []:
        path = os.path.join(ENVS, name, "bench.json")
        if os.path.exists(path):
            with open(path) as f: out[name] = {**json.load(f), "python": _python(name)}
    return out


# ---- The plan ----------------------------------------------------------------------------------------------
def plan(a, envs):
    """Every trial of the profile after the command line filters, small problems first."""
    from methods import METHODS
    import problems
    profile, trials = PROFILES[a.profile], []
    chosen = a.methods or list(METHODS)
    for m in chosen:
        if m not in METHODS: raise SystemExit(f"unknown method {m!r}; known: {' '.join(METHODS)}")
    for suite in a.suites:
        cells = [(p, n, noise, seed) for names, sizes, noises, seeds in profile[suite]
                 for p in (a.problems or names.split()) for n in (a.n or sizes) for noise in (a.noise or noises)
                 for seed in range(a.seeds or seeds)]
        for problem, n, noise, seed in dict.fromkeys(cells):
            if suite == "regression":
                D, limit = problems.dimension(problem), problems.size(problem)
                if limit is not None:
                    noise = None
                    if n > limit - min(problems.TEST_POINTS, limit // 5): continue
            elif suite == "optimization":
                if problem not in problems.TARGETS: raise SystemExit(f"{problem!r} is not one of {list(problems.TARGETS)}")
                D = problems.TARGETS[problem][1]
            else:
                if problem not in problems.FUNCTIONS: raise SystemExit(f"{problem!r} is not one of {list(problems.FUNCTIONS)}")
                D = problems.dimension(problem)
            for m in chosen:
                spec = METHODS[m]
                if spec["suite"] != suite or not spec["dims"][0] <= D <= spec["dims"][1] or n < spec["min_n"] and suite == "regression": continue
                for name, env in envs.items():
                    if env["kind"] == spec["where"]:
                        trials.append(dict(suite=suite, problem=problem, D=D, n=n, noise=noise, seed=seed, method=m,
                                           track=spec["track"], env=name))
    # A real data set comes up once per noise level: keep one. The seed before the method, so that a slow
    # moment of the machine hits every method and not one of them.
    trials = list({json.dumps(t, sort_keys=True): t for t in trials}.values())
    order = {suite: i for i, suite in enumerate(a.suites)}
    return sorted(trials, key=lambda t: (order[t["suite"]], t["n"], t["problem"], str(t["noise"]), t["seed"]))


def code_of(trial, versions):
    """The versions on which the result depends: gpCAM does not change a regression."""
    names = ["fvgp", "gpcam"] if "fvgp" in versions else [k for k in versions if k not in ("numpy", "scipy")]
    if trial["suite"] == "regression": names = [k for k in names if k != "gpcam"]
    return " ".join(f"{k}={versions[k]}" for k in names if k in versions)


def key(r):
    """Two lines with the same key measure the same thing."""
    return tuple(str(r[k]) for k in ("suite", "problem", "n", "noise", "seed", "method", "code", "machine", "threads"))


def cell(r):
    """The same without the seed and the size: what fails there at n points is not tried with more."""
    return tuple(str(r[k]) for k in ("suite", "problem", "noise", "method", "code", "machine", "threads"))


def read(path=RESULTS):
    if not os.path.exists(path): return []
    with open(path, encoding="utf-8") as f: return [json.loads(line) for line in f if line.strip()]


# ---- Running -----------------------------------------------------------------------------------------------
def machine():
    import psutil
    cpu = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f: cpu = next((s.split(":")[1].strip() for s in f if s.startswith("model name")), cpu)
    ram, cores = round(psutil.virtual_memory().total / 1e9), psutil.cpu_count(logical=False) or os.cpu_count()
    text = f"{cpu}, {cores} cores, {ram} GB, {platform.system()}"
    return hashlib.sha1((text + platform.node()).encode()).hexdigest()[:6], text


def execute(trial, python, timeout, memory_gb):
    """Run one trial in its own process, and stop it when it exceeds the time or the memory."""
    import psutil
    threads = str(trial["threads"])
    environment = {**os.environ, "PYTHONWARNINGS": "ignore",
                   **{k + "_NUM_THREADS": threads for k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "VECLIB_MAXIMUM")}}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, log = os.path.join(folder, "result.json"), os.path.join(folder, "log.txt")
        with open(log, "wb") as f:
            process = psutil.Popen([python, os.path.join(HERE, "trial.py"), json.dumps(trial), path],
                                   stdout=f, stderr=subprocess.STDOUT, env=environment, cwd=folder)
            start, peak, stopped = time.monotonic(), 0., None
            while stopped is None:
                try:
                    process.wait(.1)
                    break
                except psutil.TimeoutExpired: pass
                try:
                    family = [process, *process.children(recursive=True)]
                    now = sum(p.memory_info().rss for p in family) / 1e9
                except psutil.Error: continue       # it ended in between
                peak = max(peak, now)
                if now > memory_gb: stopped = {"status": "memory", "error": f"stopped above {memory_gb:.1f} GB"}
                elif time.monotonic() - start > timeout:
                    stopped = {"status": "timeout", "error": f"stopped after {timeout:g} s"}
            if stopped:
                for p in family:
                    try: p.kill()
                    except psutil.Error: pass
                process.wait()
                return {**stopped, "mem_gb": peak}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                try: return json.load(f)
                except ValueError: pass
        with open(log, encoding="utf-8", errors="replace") as f: tail = f.read()[-300:]
        # Linux ends a process with signal 9 when the memory of the machine is full
        status = "memory" if process.returncode == -9 else "error"
        return {"status": status, "error": f"exit code {process.returncode}: {tail}", "mem_gb": peak}


def run(a):
    envs = {k: v for k, v in environments().items() if not a.envs or k in a.envs}
    missing = set(a.envs or []) - set(envs)
    if missing or not envs: raise SystemExit(f"no environment {', '.join(missing)}: see `python bench.py env -h`")
    import psutil
    profile, (machine_id, machine_text) = PROFILES[a.profile], machine()
    timeout = a.timeout or profile["timeout"]
    memory = a.memory or .85 * psutil.virtual_memory().available / 1e9
    limits = {"regression": timeout, "optimization": LOOP * timeout, "mapping": LOOP * timeout}
    threads = a.threads or psutil.cpu_count(logical=False) or os.cpu_count()
    versions = {name: identify(env) for name, env in envs.items()}
    todo = plan(a, envs)
    done, too_big, gone = {}, {}, set()

    def note(r):
        """Remember what a finished trial says about the ones to come."""
        done[key(r)] = r
        if r["status"] in ("timeout", "memory"): too_big[cell(r)] = min(r["n"], too_big.get(cell(r), r["n"]))
        if r["status"] == "unsupported": gone.add((r["method"], r["code"]))
    for r in read(a.out):
        # what was stopped by smaller limits than today's deserves another chance
        if r["status"] == "timeout" and r["timeout_s"] < limits[r["suite"]] or \
                r["status"] == "memory" and r["memory_limit_gb"] < .9 * memory: continue
        if r["status"] == "skipped" or r["status"] == "error" and a.retry_errors: continue
        note(r)
    for t in todo: t.update(threads=threads, machine=machine_id, code=code_of(t, versions[t["env"]]))
    todo = [t for t in todo if key(t) not in done]
    if not a.dry_run:
        import problems
        for name in sorted({t["problem"] for t in todo if t["suite"] == "regression" and problems.is_real(t["problem"])}):
            try: problems.load(name)        # the first time, some of them are downloaded
            except Exception as e:
                print(f"Left out: the data of {name} cannot be read ({type(e).__name__}: {e})")
                todo = [t for t in todo if t["problem"] != name]
    print(f"{len(todo)} trials to run ({len(done)} lines already there), {machine_text}, {threads} threads, at most "
          f"{timeout:g} s (loops {LOOP} times that) and {memory:.1f} GB each: {a.out}")
    counts = {}
    for t in todo: counts[t["suite"], t["method"], t["env"]] = counts.get((t["suite"], t["method"], t["env"]), 0) + 1
    if a.dry_run:
        for (suite, m, env), c in counts.items(): print(f"  {suite:13s} {m:18s} {env:14s} {c:5d}")
        print(f"At most {sum(limits[t['suite']] for t in todo) / 3600:.1f} h, if every trial ran into the time limit.")
        return
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    start = time.monotonic()
    for i, t in enumerate(todo, 1):
        busy, limit = psutil.cpu_percent(.2), limits[t["suite"]]
        begun = time.monotonic()
        if (t["method"], t["code"]) in gone: result = {"status": "unsupported", "error": "see the first such trial"}
        elif too_big.get(cell(t), 10 ** 12) <= t["n"]:
            result = {"status": "skipped", "error": f"already too slow or too large with {too_big[cell(t)]} points"}
        else: result = execute(t, envs[t["env"]]["python"], limit, memory)
        r = {"schema": SCHEMA, **t, "versions": versions[t["env"]], "machine_text": machine_text, "timeout_s": limit,
             "memory_limit_gb": round(memory, 1), "busy_before": busy, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **result}
        note(r)
        with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(r) + "\n")
        value = r.get("regret", r.get("rmse"))
        print(f"[{i}/{len(todo)} {(time.monotonic() - start) / 60:.0f} min] {t['suite'][:3]} {t['problem']:12s} D={t['D']:<2d} "
              f"n={t['n']:<7d} {t['method']:17s} {t['env']:12s} " +
              (f"error {value:.4f}  {r['train_s']:.2f} s" if r["status"] == "ok" else r["status"]) +
              (f"  (machine {busy:.0f}% busy before)" if busy > 25 and time.monotonic() - begun > .5 else ""), flush=True)
    write_report(a)


def write_report(a):
    import report
    rows = read(a.out)
    if not rows: raise SystemExit(f"no results in {a.out}")
    path = os.path.join(os.path.dirname(os.path.abspath(a.out)), "report.html")
    with open(path, "w", encoding="utf-8") as f: f.write(report.html(rows, baseline=getattr(a, "baseline", None)))
    print("Report:", path)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("env", help="create or update an environment")
    p.add_argument("name")
    p.add_argument("--fvgp", help="folder, branch, commit, pypi or pypi==VERSION (default: this checkout)")
    p.add_argument("--gpcam", help="the same (default: the folder gpCAM beside this checkout, else pypi)")
    p.add_argument("--competitors", action="store_true", help="the other libraries instead")
    p = commands.add_parser("run", help="run what is not measured yet")
    p.add_argument("--profile", choices=PROFILES, default="quick")
    p.add_argument("--suites", nargs="+", choices=["regression", "optimization", "mapping"],
                   default=["regression", "optimization", "mapping"])
    p.add_argument("--envs", nargs="+", help="only these environments")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--problems", nargs="+", help="instead of those of the profile, for the chosen suite")
    p.add_argument("--n", nargs="+", type=int, help="instead of the sizes of the profile")
    p.add_argument("--noise", nargs="+", type=float)
    p.add_argument("--seeds", type=int, help="number of repetitions")
    p.add_argument("--timeout", type=float, help=f"seconds per regression, {LOOP} times that per loop")
    p.add_argument("--memory", type=float, help="GB per trial (default: 85%% of what is free)")
    p.add_argument("--threads", type=int, help="threads per trial (default: the number of cores)")
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="only show the plan")
    p.add_argument("--out", default=RESULTS)
    p = commands.add_parser("report", help="write report.html from the results")
    p.add_argument("--out", default=RESULTS, help="the results file")
    p.add_argument("--baseline", help="environment that the other versions are compared with")
    a = parser.parse_args(arguments)
    if a.command == "env": return make_environment(a)
    if a.command == "run":
        if a.problems and len(a.suites) != 1: raise SystemExit("--problems needs one --suites")
        try: import psutil  # noqa: F401
        except ImportError:     # any environment has it
            for env in environments().values():
                raise SystemExit(subprocess.call([env["python"], os.path.abspath(__file__), *(arguments or sys.argv[1:])]))
            raise SystemExit("make an environment first: python bench.py env main")
        return run(a)
    write_report(a)


if __name__ == "__main__":
    main()

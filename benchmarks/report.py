"""results.jsonl -> one HTML page, in French, that needs nothing else. Used by bench.py."""
import html as _html
from collections import defaultdict

import numpy as np
from methods import METHODS

GROUPS = [("1-D", 1, 1), ("2-D", 2, 2), ("3 à 5-D", 3, 5), ("6 à 10-D", 6, 10), ("plus de 10-D", 11, 10 ** 9)]
STATUS = {"timeout": "trop lent", "memory": "mémoire pleine", "skipped": "sauté (échec avec moins de points)",
          "error": "erreur", "unsupported": "absent de cette version"}
FLOORS = {"random", "sobol", "random_map", "sobol_map", "mean", "trees"}


def esc(s): return _html.escape(str(s), quote=True)


def group_of(D): return next(g for g, low, high in GROUPS if low <= D <= high)


def number(v):
    if v is None or np.isnan(v): return "–"
    if np.isinf(v): return "échec"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"


def seconds(v):
    if v is None or np.isnan(v): return ""
    if v < 1e-3: return "< 1 ms"
    return f"{v:.2g} s" if v < 10 else f"{v:.0f} s" if v < 600 else f"{v / 60:.0f} min"


def latest(rows):
    """The last line of every trial, for the last version measured in each environment, on the last machine."""
    machine = rows[-1]["machine"], rows[-1]["threads"]
    rows = [r for r in rows if (r["machine"], r["threads"]) == machine]
    code = {(r["env"], r["suite"]): r["code"] for r in rows}
    out = {}
    for r in rows:
        if r["code"] == code[r["env"], r["suite"]]:
            out[r["suite"], r["problem"], r["n"], r["noise"], r["seed"], r["method"], r["env"]] = r
    return list(out.values())


class Page:
    def __init__(self, rows, baseline):
        self.rows = rows
        ours = list(dict.fromkeys(r["env"] for r in rows if METHODS.get(r["method"], {}).get("where") == "ours"))
        self.ours = ours
        self.baseline = baseline if baseline in ours else ("main" if "main" in ours else ours[0] if ours else None)
        self.parts = []

    def name(self, method, env):
        return f"{method} · {env}" if env in self.ours and len(self.ours) > 1 else method

    def family(self, method):
        if method in FLOORS: return "floor"
        return "ours" if METHODS.get(method, {}).get("where") == "ours" else "other"

    def add(self, s): self.parts.append(s)

    # ---- Regression
    def factors(self, rows):
        """Error of each trial divided by the lowest error reached on the same data; infinite if it failed."""
        best = defaultdict(lambda: np.inf)
        def data(r): return r["problem"], r["n"], r["noise"], r["seed"]
        for r in rows:
            if r["status"] == "ok": best[data(r)] = min(best[data(r)], r["rmse"])
        return [(r, r["rmse"] / best[data(r)] if r["status"] == "ok" else np.inf) for r in rows
                if np.isfinite(best[data(r)]) and r["status"] != "unsupported"]

    def summary(self, rows):
        by = defaultdict(list)
        for r, f in self.factors(rows): by[r["method"], r["env"]].append((r, f))
        lines = []
        for (m, env), v in by.items():
            f, ok = np.array([a for _, a in v]), [r for r, _ in v if r["status"] == "ok"]
            def median(k): return np.median([r[k] for r in ok if k in r]) if any(k in r for r in ok) else np.nan
            lines.append((len(v), -np.mean(f <= 1.1), np.median(f), [
                self.label(m, env), f"{100 * np.mean(f <= 1.1):.0f} %", number(np.median(f)),
                "–" if np.isnan(median("cover95")) else f"{100 * median('cover95'):.0f} %", number(median("crps")),
                f"{len(ok)}/{len(v)}", f"{max((r['n'] for r in ok), default=0):,}".replace(",", " "),
                f"{max((r['mem_gb'] for r in ok), default=0):.1f} Go"]))
        self.table(["Modèle", "À moins de 10 % du meilleur", "Erreur médiane / meilleure", "Couverture à 95 %",
                    "CRPS médian", "Réussis", "Plus grand n réussi", "Mémoire max."],
                   [c for *_, c in sorted(lines, key=lambda a: (2 * a[0] < max(b[0] for b in lines), *a[1:3]))])

    def label(self, m, env):
        note = METHODS.get(m, {}).get("note", "")
        return f'<span class="dot {self.family(m)}"></span><span title="{esc(note)}">{esc(self.name(m, env))}</span>'

    def table(self, head, lines):
        self.add('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" +
                 "".join("<tr>" + "".join(f"<td>{c}</td>" for c in line) + "</tr>" for line in lines) +
                 "</tbody></table></div>")

    def map(self, rows):
        """Methods against dimension and size: error factor, and the training time below it."""
        cells, columns, methods = defaultdict(list), set(), {}
        for r, f in self.factors(rows):
            c = next(i for i, g in enumerate(GROUPS) if g[0] == group_of(r["D"])), r["n"]
            cells[(r["method"], r["env"]), c].append((r, f))
            columns.add(c), methods.setdefault((r["method"], r["env"]), []).append(f)
        columns = sorted(columns)
        value = {k: np.median([f for _, f in v]) for k, v in cells.items()}
        best = {c: min(v for (m, d), v in value.items() if d == c) for c in columns}
        groups = [(GROUPS[g][0], sum(c[0] == g for c in columns)) for g in dict.fromkeys(c[0] for c in columns)]
        out = '<div class="scroll"><table class="map"><thead><tr><th rowspan="2">Modèle</th>' + \
            "".join(f'<th colspan="{k}">{g}</th>' for g, k in groups) + "</tr><tr>" + \
            "".join(f"<th>n = {n:,}</th>".replace(",", " ") for _, n in columns) + "</tr></thead><tbody>"
        most = max(map(len, methods.values()))      # what ran on few of the problems comes last
        order = sorted(methods, key=lambda k: (2 * len(methods[k]) < most, np.median(methods[k]), np.mean(np.isinf(methods[k]))))
        for k in order:
            out += f"<tr><td>{self.label(*k)}</td>"
            for c in columns:
                v = cells.get((k, c))
                if not v:
                    out += '<td class="none">–</td>'
                    continue
                f, ok = value[k, c], [r for r, _ in v if r["status"] == "ok"]
                why = ", ".join(sorted({STATUS[r["status"]] for r, _ in v if r["status"] != "ok"}))
                shade = 5 if np.isinf(f) else sum(f > limit for limit in (1.1, 1.3, 2, 4))
                time = seconds(np.median([r["train_s"] for r in ok])) if ok else ""
                missing = f" · {len(ok)}/{len(v)}" if len(ok) < len(v) else ""
                out += f'<td class="s{shade}" title="{esc(why)}">' + ("<b>" if f == best[c] else "") + \
                    (esc(why.split(" (")[0]) if np.isinf(f) else "× " + number(f)) + ("</b>" if f == best[c] else "") + \
                    f"<small>{time}{missing}</small></td>"
            out += "</tr>"
        self.add(out + "</tbody></table></div>")

    def tradeoff(self, rows):
        """One panel per size: training time against error, one dot per model."""
        by = defaultdict(lambda: defaultdict(list))
        for r, f in self.factors(rows):
            if r["method"] != "mean" and (r["env"] not in self.ours or r["env"] == self.baseline or
                                          not any(q["method"] == r["method"] and q["env"] == self.baseline and
                                                  q["status"] != "unsupported" for q in rows)):
                by[r["n"]][r["method"]].append((r, f))
        self.add('<p class="legend"><span class="dot ours"></span>fvGP <span class="dot other"></span>concurrents '
                 '<span class="dot floor"></span>pas un GP</p><div class="panels">')
        for n in sorted(by):
            points = []
            for m, v in by[n].items():
                f = np.median([a for _, a in v])
                times = [r["train_s"] for r, _ in v if r["status"] == "ok"]
                if np.isfinite(f): points.append((max(np.median(times), 1e-3), min(f, 20.), f, m))
            if points: self.add(self.scatter(points, f"n = {n:,}".replace(",", " ")))
        self.add("</div>")

    def scatter(self, points, title):
        W, H, L, R, T, B = 460, 320, 44, 96, 30, 40
        lx = np.log10([p[0] for p in points])
        x0, x1 = np.floor(lx.min()), max(np.ceil(lx.max()), np.floor(lx.min()) + 1)
        top = np.log10(max(2., max(p[1] for p in points) * 1.08))
        def X(t): return L + (np.log10(t) - x0) / (x1 - x0) * (W - L - R)
        def Y(f): return H - B - 12 - np.log10(f) / top * (H - B - 12 - T)
        s = f'<figure><svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}"><text class="title" x="{L}" y="16">{esc(title)}</text>'
        for f in (1, 1.5, 2, 3, 5, 10, 20):
            if np.log10(f) <= top:
                s += f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(f):.1f}" y2="{Y(f):.1f}"/><text class="tick" x="{L - 6}" y="{Y(f) + 4:.1f}" text-anchor="end">× {f:g}</text>'.replace(".5<", ",5<")
        for k in range(int(x0), int(x1) + 1):
            s += f'<text class="tick" x="{X(10. ** k):.1f}" y="{H - B + 16}" text-anchor="middle">{f"{10. ** k:g}".replace(".", ",")} s</text>'
        s += f'<text class="tick" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">temps d\'entraînement</text>'
        placed = []     # labels move up until they are free of the others
        for t, f, true, m in sorted(points, key=lambda p: -Y(p[1])):
            x, y, width = X(t), Y(f), 6.2 * len(m)
            ly = y + 4
            while any(abs(ly - b) < 11 and x + 8 < a + w and a < x + 8 + width for a, b, w in placed): ly -= 1
            placed.append((x + 8, ly, width))
            tip = f"{m} : erreur × {number(true)}, {seconds(t)}"
            s += (f'<line class="lead" x1="{x:.1f}" y1="{y:.1f}" x2="{x + 7:.1f}" y2="{ly - 4:.1f}"/>' if y + 4 - ly > 8 else "") + \
                f'<circle class="{self.family(m)}" cx="{x:.1f}" cy="{y:.1f}" r="5" data-tip="{esc(tip)}"/>' \
                f'<text class="name" x="{x + 8:.1f}" y="{ly:.1f}">{esc(m)}</text>'
        return s + "</svg></figure>"

    # ---- Versions
    def versions(self):
        if len(self.ours) < 2: return
        self.add(f"<h2>Tes versions, comparées à « {esc(self.baseline)} »</h2><p>Rapports calculés essai par essai, sur les "
                 "mêmes données : moins de 1 est mieux que la référence. L'intervalle vient d'un rééchantillonnage "
                 "(<i>bootstrap</i>) des problèmes ; s'il contient 1, la différence n'est pas établie.</p>")
        def data(r): return r["suite"], r["problem"], r["n"], r["noise"], r["seed"], r["method"]
        reference = {data(r): r for r in self.rows if r["env"] == self.baseline}
        pairs, lost = defaultdict(list), defaultdict(int)
        for r in self.rows:
            q = reference.get(data(r))
            if q is None or r["env"] not in self.ours or r["env"] == self.baseline: continue
            if r["status"] == q["status"] == "ok": pairs[r["method"], r["env"]].append((r, q))
            elif q["status"] == "ok" and r["status"] != "unsupported": lost[r["method"], r["env"]] += 1
        rng, lines = np.random.default_rng(0), []

        def ratio(v, value):
            """Geometric mean, every problem with the same weight, and its interval."""
            by = defaultdict(list)
            for r, q in v: by[r["problem"], r["n"]].append(np.log((value(r) + 1e-4) / (value(q) + 1e-4)))
            means = np.array([np.mean(a) for a in by.values()])
            text = number(np.exp(means.mean()))
            if len(means) < 4: return text
            low, high = np.exp(np.quantile(rng.choice(means, (2000, len(means))).mean(1), [.025, .975]))
            return f"{text} <small>[{number(low)} ; {number(high)}]</small>"
        for (m, env), v in sorted(pairs.items(), key=lambda a: (a[0][1], a[0][0])):
            lines.append([self.label(m, env), ratio(v, lambda r: r.get("regret", r.get("rmse"))),
                          ratio(v, lambda r: r["train_s"]), len(v), lost[m, env] or "–"])
        if lines: self.table(["Modèle", "Erreur (ou regret)", "Temps", "Essais comparés", "Échecs nouveaux"], lines)
        else: self.add("<p>Aucun essai commun pour l'instant.</p>")

    # ---- Optimization and mapping
    def optimization(self, rows):
        by = defaultdict(lambda: defaultdict(list))
        for r in rows: by[r["problem"], r["D"], r["noise"], r["n"]][r["method"], r["env"]].append(r)
        colors = {m: i for i, m in enumerate(k for k, v in METHODS.items() if v["suite"] == "optimization" and k not in FLOORS)}
        self.add('<p class="legend">' + " ".join(f'<span class="key c{i}"></span>{m}' for m, i in colors.items()) +
                 ' <span class="key cf"></span>random, sobol</p><div class="panels">')
        for (problem, D, noise, n), methods in by.items():
            lines = []
            for (m, env), v in methods.items():
                ok = [r["curve"] for r in v if r["status"] == "ok"]
                if ok and (env not in self.ours or env == self.baseline or (m, self.baseline) not in methods or
                           not any(r["status"] == "ok" for r in methods[m, self.baseline])):
                    lines.append((m, np.median(ok, axis=0)))
            if lines: self.add(self.curves(lines, colors, f"{problem}, {D}-D, bruit {100 * noise:g} %"))
        self.add("</div>")
        lines = []
        for (problem, D, noise, n), methods in by.items():
            block = []
            for (m, env), v in methods.items():
                ok = [r for r in v if r["status"] == "ok"]
                if not ok: continue
                q = np.quantile([r["regret"] for r in ok], [.25, .5, .75])
                block.append((q[1], [f"{esc(problem)} ({D}-D, bruit {100 * noise:g} %)", self.label(m, env), f"{q[1]:.4f}",
                                     f"{q[0]:.4f} à {q[2]:.4f}", f"{np.median([r['regret_picked'] for r in ok]):.4f}",
                                     seconds(np.median([r["ask_s"] for r in ok])), f"{len(ok)}/{len(v)}"]))
            lines += [c for _, c in sorted(block, key=lambda a: a[0])]
        self.table(["Fonction", "Méthode", "Regret final médian", "Moitié centrale des tirages",
                    "Regret du point au meilleur résultat mesuré", "Temps par point", "Réussis"], lines)

    def curves(self, lines, colors, title):
        W, H, L, R, T, B = 460, 260, 50, 14, 30, 40
        low = max(1e-4, min(c[-1] for _, c in lines))
        bottom, last = np.floor(np.log10(low)), max(len(c) for _, c in lines) - 1
        def X(i): return L + i / max(last, 1) * (W - L - R)
        def Y(v): return T + (np.log10(2.) - np.log10(max(v, 10 ** bottom))) / (np.log10(2.) - bottom) * (H - B - T)
        s = f'<figure><svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}"><text class="title" x="{L}" y="16">{esc(title)}</text>'
        for k in range(int(bottom), 1):
            s += f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(10. ** k):.1f}" y2="{Y(10. ** k):.1f}"/><text class="tick" x="{L - 6}" y="{Y(10. ** k) + 4:.1f}" text-anchor="end">{f"{10. ** k:g}".replace(".", ",")}</text>'
        for i in sorted({0, last // 2, last}):
            s += f'<text class="tick" x="{X(i):.1f}" y="{H - B + 16}" text-anchor="middle">{i}</text>'
        s += f'<text class="tick" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">points mesurés après le départ</text>'
        for m, c in sorted(lines, key=lambda a: a[0] in colors):
            path = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(c))
            tip = f"{m} : regret final {c[-1]:.4f}"
            s += f'<polyline class="c{colors.get(m, "f")}" points="{path}"/><polyline class="hit" points="{path}" data-tip="{esc(tip)}"/>'
        return s + "</svg></figure>"

    def mapping(self, rows):
        by = defaultdict(list)
        for r in rows: by[r["problem"], r["D"], r["n"], r["method"], r["env"]].append(r)
        lines = []
        for (problem, D, n, m, env), v in by.items():
            ok = [r for r in v if r["status"] == "ok"]
            if ok: lines.append(((problem, np.median([r["rmse"] for r in ok])), [
                f"{esc(problem)} ({D}-D)", self.label(m, env), number(np.median([r["rmse_half"] for r in ok])),
                number(np.median([r["rmse"] for r in ok])), seconds(np.median([r["ask_s"] for r in ok])), f"{len(ok)}/{len(v)}"]))
        self.table(["Fonction", "Choix des points", "Erreur à mi-parcours", "Erreur finale", "Temps par point", "Réussis"],
                   [c for _, c in sorted(lines, key=lambda a: a[0])])

    def failures(self):
        by = defaultdict(list)
        for r in self.rows:
            if r["status"] not in ("ok", "skipped", "unsupported"):
                by[r["method"], r["env"], r["status"], r.get("error", "")[:160]].append(r)
        if not by: return self.add("<p>Aucun.</p>")
        self.table(["Modèle", "Quoi", "Où", "Message"], [
            [self.label(m, env), STATUS[status], esc(", ".join(sorted({f"{r['problem']} (n = {r['n']})" for r in v}))), esc(e)]
            for (m, env, status, e), v in sorted(by.items())])

    def build(self):
        rows, last = self.rows, self.rows[-1]
        regression = [r for r in rows if r["suite"] == "regression"]
        self.add(f"<h1>Le grand test de fvGP et gpCAM</h1><p>{esc(last['machine_text'])}, {last['threads']} fils "
                 f"(<i>threads</i>), {len(rows)} essais dont {sum(r['status'] == 'ok' for r in rows)} réussis, dernier le "
                 f"{esc(last['time'].replace('T', ' à '))}.</p><p>" + "<br>".join(
                     f"<b>{esc(env)}</b> : " + esc(", ".join(f"{k} {v}" for k, v in next(
                         r["versions"] for r in reversed(rows) if r["env"] == env).items()))
                     for env in dict.fromkeys(r["env"] for r in rows)) + "</p>")
        noisy = [r for r in rows if r["busy_before"] > 25]
        if len(noisy) > .1 * len(rows):
            self.add(f"<p><b>Attention :</b> la machine était occupée avant {len(noisy)} essais, les temps sont moins sûrs.</p>")
        for track, title, text in (
                ("default", "Régression, réglages par défaut", "Ce qu'obtient un utilisateur qui ne règle rien."),
                ("matched", "Régression, réglages identiques", "Même modèle partout : noyau (<i>kernel</i>) de Matérn 3/2, "
                 "une longueur par dimension, bruit appris. Les erreurs doivent être presque égales ; c'est le temps qui compare "
                 "les programmes.")):
            part = [r for r in regression if r["track"] == track]
            if not self.factors(part): continue
            self.add(f"<h2>{title}</h2><p>{text}</p><h3>Où chacun est bon</h3><p>Erreur (<i>RMSE</i>) divisée par la plus "
                     "petite erreur obtenue sur les mêmes données, médiane des essais, et temps d'entraînement. En gras, le "
                     "meilleur de la colonne. Un échec compte comme une erreur infinie.</p>")
            self.map(part)
            self.add("<h3>Erreur et temps</h3><p>En bas à gauche : précis et rapide.</p>")
            self.tradeoff(part)
            self.add("<h3>Résumé</h3><p>Couverture : part des nouvelles mesures dans l'intervalle à 95 %, donc 95 % est "
                     "l'idéal. CRPS : erreur qui tient compte des barres d'erreur, plus bas est mieux.</p>")
            self.summary(part)
        self.versions()
        optimization = [r for r in rows if r["suite"] == "optimization" and r["status"] != "unsupported"]
        if optimization:
            self.add("<h2>Optimisation : trouver le maximum</h2><p>Regret : 0 au maximum de la fonction, 1 pour un point "
                     "au hasard en moyenne. Courbes : médiane des tirages, échelle logarithmique.</p>")
            self.optimization(optimization)
        mapping = [r for r in rows if r["suite"] == "mapping" and r["status"] != "unsupported"]
        if mapping:
            self.add("<h2>Cartographie : bien connaître toute la surface</h2><p>Le même GP de scikit-learn est ajusté aux "
                     "points de chaque méthode : seul le choix des points est jugé.</p>")
            self.mapping(mapping)
        self.add("<h2>Échecs</h2>")
        self.failures()
        return "\n".join(self.parts)


LIGHT = "--bg:#fff;--ink:#191919;--soft:#666;--line:#e4e4e4;--c0:#257de0;--c1:#f47230;--c2:#00b894;--c3:#f2a600;" \
    "--c4:#ee7fac;--c5:#008a17;--c6:#6a4ce2;--c7:#ec4647;--s0:#fff;--s1:#e3effc;--s2:#c3dcf8;--s3:#93c0f1;--s4:#5f9fe8;--s5:#eee"
DARK = "--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;--c0:#338ced;--c1:#e76624;--c2:#00a888;--c3:#d28e05;" \
    "--c4:#e24d8b;--c5:#0aac23;--c6:#9887ef;--c7:#eb6263;--s0:#191919;--s1:#1b2a3a;--s2:#1c3a59;--s3:#1d4c7c;--s4:#1f5f9f;--s5:#2a2a2a"
CSS = """
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1200px;padding:24px}
h2{margin-top:48px;border-top:1px solid var(--line);padding-top:24px}p{max-width:75ch}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:5px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--soft);font-weight:600}td:last-child{white-space:normal}
.map td,.map th{border-left:2px solid var(--bg)}.map small{display:block;color:var(--ink);opacity:.75}
.map td:first-child,.map th:first-child{position:sticky;left:0;background:var(--bg)}
.none{color:var(--soft)}.s0{background:var(--s0)}.s1{background:var(--s1)}.s2{background:var(--s2)}.s3{background:var(--s3)}
.s4{background:var(--s4)}.s5{background:var(--s5);color:var(--soft)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}.legend .dot,.legend .key{margin-left:14px}
.dot.ours{background:var(--c0)}.dot.other{background:var(--c1)}.dot.floor{background:var(--soft)}
circle{stroke:var(--bg);stroke-width:2}circle.ours{fill:var(--c0)}circle.other{fill:var(--c1)}circle.floor{fill:var(--soft)}
.key{display:inline-block;width:16px;height:3px;margin-right:6px;vertical-align:middle}
.panels{display:flex;flex-wrap:wrap;gap:16px}figure{margin:0;flex:1 1 400px;max-width:560px}svg{width:100%;height:auto}
.title{font-weight:600;font-size:13px;fill:var(--ink)}.tick{font-size:11px;fill:var(--soft)}.name{font-size:11px;fill:var(--ink)}
.grid{stroke:var(--line)}.lead{stroke:var(--soft)}polyline{fill:none;stroke-width:2;stroke-linejoin:round}
polyline.hit{stroke:transparent;stroke-width:12}
#tip{position:fixed;display:none;background:var(--ink);color:var(--bg);padding:4px 8px;border-radius:4px;font-size:13px;pointer-events:none}
""" + "".join(f"polyline.c{i}{{stroke:var(--c{i})}}.key.c{i}{{background:var(--c{i})}}" for i in range(8)) + \
    "polyline.cf{stroke:var(--soft)}.key.cf{background:var(--soft)}"
JS = """const tip=document.getElementById('tip');
addEventListener('pointermove',e=>{const t=e.target.dataset&&e.target.dataset.tip;tip.style.display=t?'block':'none';
if(t){tip.textContent=t;tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=e.clientY+14+'px'}})"""


def html(rows, baseline=None):
    body = Page(latest(rows), baseline).build()
    return f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Le grand test de fvGP et gpCAM</title><style>:root{{color-scheme:light;{LIGHT}}}
@media (prefers-color-scheme:dark){{:root:where(:not([data-theme=light])){{color-scheme:dark;{DARK}}}}}
:root[data-theme=dark]{{color-scheme:dark;{DARK}}}{CSS}</style></head><body>{body}<div id="tip"></div><script>{JS}</script></body></html>"""

import json
import math

from petal.eval.registry import REPORTS_DIR, RESULTS_DIR, SUITES_DIR, load_registry, load_suite


def latest_runs(results_dir=RESULTS_DIR):
    runs = {}
    for meta_path in sorted(results_dir.glob("*/*/*/meta.json")):
        run = meta_path.parent
        runs[(run.parents[1].name, run.parents[0].name)] = run
    return runs


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def metric(results, task, name):
    entry = results["results"].get(task, {})
    if "," in name:
        base, specific = name.split(",", 1)
        return number(entry.get(name)), number(entry.get(f"{base}_stderr,{specific}"))
    return number(entry.get(f"{name},none")), number(entry.get(f"{name}_stderr,none"))


def collect(suite, registry, results_dir=RESULTS_DIR):
    rows = []
    for (model_name, suite_name), run in latest_runs(results_dir).items():
        if suite_name != suite.name or model_name not in registry:
            continue
        results = json.loads((run / "results.json").read_text())
        meta = json.loads((run / "meta.json").read_text())
        model = registry[model_name]
        rows.append(
            {
                "model": model,
                "meta": meta,
                "run": run.name,
                "date": (meta.get("date") or "").replace("T", " "),
                "scores": {t.name: metric(results, t.name, t.primary) for t in suite.tasks},
            }
        )
    order = list(registry)
    rows.sort(key=lambda r: order.index(r["model"].name))
    return rows


def consistency_warnings(rows):
    warnings = []
    for label, getter in [
        ("lm-eval version", lambda m: m["lm_eval"]),
        ("protocol version", lambda m: m["protocol"]),
        ("few-shot count", lambda m: m["suite"]["num_fewshot"]),
        ("example limit", lambda m: m["suite"]["limit"]),
        ("device", lambda m: m["device"]),
    ]:
        values = sorted({str(getter(r["meta"])) for r in rows})
        if len(values) > 1:
            warnings.append(f"Runs use different values of **{label}**: {', '.join(values)}.")
    if any(r["meta"].get("mini_eval", r["meta"].get("mini_llm_eval", {})).get("dirty") is not False for r in rows):
        warnings.append("Some runs come from a modified or untracked working tree.")
    if any(r["meta"].get("allow_unpinned") for r in rows):
        warnings.append("Some runs evaluated a local checkpoint without a sha256 pin in models.yaml (provisional numbers).")
    if any(r["meta"]["suite"]["limit"] for r in rows):
        warnings.append("Some runs use only the first examples of each benchmark (limit set).")
    return warnings


def format_cell(value, stderr):
    if value is None:
        return ""
    return f"{value:.3f} ± {stderr:.3f}" if stderr is not None else f"{value:.3f}"


def markdown_table(suite, rows):
    header = ["Model", "Run date", "Non-embedding params", "Tokens seen"] + [f"{t.name} ({t.primary})" for t in suite.tasks]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        m = r["model"]
        cells = [
            m.name,
            r["date"],
            f"{m.non_embedding_params / 1e6:.1f}M",
            f"{m.tokens_seen / 1e9:.2f}B" if m.tokens_seen is not None else "unknown",
        ]
        cells += [format_cell(*r["scores"][t.name]) for t in suite.tasks]
        lines.append("| " + " | ".join(cells) + " |")
    chance = ["Random guessing", "", "", ""] + ["" if t.chance is None else f"{t.chance:.3f}" for t in suite.tasks]
    lines.append("| " + " | ".join(chance) + " |")
    return "\n".join(lines)


MODEL_COLORS = {
    "petal-1-150M": "#ffd21d",
    "petal-1-150M-base": "#ffe066",
    "petal-1-150M-local": "#fff3a0",
    "mini-llm-150M-base": "#d19c00",
    "gpt2-small": "#34d399",
    "SmolLM2-135M": "#fb923c",
    "pythia-160m-step143000": "#1d4ed8",
    "pythia-70m-step143000": "#60a5fa",
    "gemma-3-270m": "#a78bfa",
}
FALLBACK_COLORS = ["#f472b6", "#22d3ee", "#fb7185", "#4ade80", "#e879f9"]


def model_colors(rows):
    colors = {}
    fallback = 0
    for r in rows:
        name = r["model"].name
        if name in colors:
            continue
        colors[name] = MODEL_COLORS.get(name) or FALLBACK_COLORS[fallback % len(FALLBACK_COLORS)]
        if name not in MODEL_COLORS:
            fallback += 1
    return colors


def legend_entries(rows, colors):
    entries = []
    for r in rows:
        name = r["model"].name
        if name not in [entry[0] for entry in entries]:
            entries.append((name, colors[name]))
    return entries


def short_name(name):
    return name.replace("-step143000", "")


def plot_scores(suite, rows, x_attr, xlabel, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = [t for t in suite.tasks if any(r["scores"][t.name][0] is not None for r in rows)]
    if not tasks:
        return None
    plt.rcParams.update(
        {
            "figure.facecolor": "#060709",
            "axes.facecolor": "#101218",
            "axes.edgecolor": "#1f242e",
            "axes.labelcolor": "#f5f3ec",
            "text.color": "#f5f3ec",
            "xtick.color": "#9a968c",
            "ytick.color": "#9a968c",
            "grid.color": "#1c1f26",
        }
    )
    colors = model_colors(rows)
    cols = min(3, len(tasks))
    nrows = -(-len(tasks) // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(5.4 * cols, 4 * nrows), squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        ax.set_xscale("log")
        points = []
        known = []
        for r in rows:
            score = r["scores"][task.name]
            if score[0] is None:
                continue
            x = getattr(r["model"], x_attr)
            points.append((r["model"], x, score))
            if x is not None:
                known.append(x)
        has_unknown = any(x is None for _, x, _ in points)
        x_unknown = max(known) * 1.6 if known else 1.0
        for index, (model, x, score) in enumerate(points):
            px = x_unknown if x is None else x
            color = colors[model.name]
            ax.errorbar(
                px,
                score[0],
                yerr=score[1] or 0,
                marker="s" if x is None else "o",
                color=color,
                capsize=3,
                linestyle="none",
                markersize=6,
            )
        if known:
            left = min(known) * 0.6
            right = x_unknown * 1.6 if has_unknown else max(known) * 1.5
            ax.set_xlim(left, right)
        ticks = []
        decade = 10 ** math.floor(math.log10(left))
        while decade <= right:
            if not has_unknown or decade < x_unknown / 1.8:
                ticks.append(decade)
            decade *= 10
        if has_unknown:
            ticks.append(x_unknown)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["unknown" if has_unknown and t == x_unknown else human_number(t) for t in ticks], fontsize=8)
        if task.chance is not None:
            ax.axhline(task.chance, linestyle="--", color="#d19c00", linewidth=1)
        ax.set_title(f"{task.name} ({task.primary})", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.5)
    for ax in list(axes.flat)[len(tasks) :]:
        ax.axis("off")
    from matplotlib.lines import Line2D

    entries = legend_entries(rows, colors)
    handles = [Line2D([0], [0], marker="o", linestyle="none", color=color, label=short_name(name)) for name, color in entries]
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_path, dpi=130, facecolor="#060709")
    plt.close(fig)
    return out_path


def human_number(n):
    n = float(n)
    for suffix, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= div * 0.9:
            return f"{n / div:.4g}{suffix}"
    return f"{n:.4g}"

BASE_MODEL_NAME = "petal-1-150M-base"
BASE_FORMAT_NOTE = "The assistant is evaluated in base format, not a verdict of chat quality."


def write_report(suite, rows, reports_dir, stem, with_base=False):
    tokens_png = plot_scores(suite, rows, "tokens_seen", "tokens seen", reports_dir / f"{stem}_vs_tokens.png")
    params_png = plot_scores(
        suite, rows, "non_embedding_params", "non-embedding parameters", reports_dir / f"{stem}_vs_params.png"
    )
    meta = rows[0]["meta"]
    parts = [
        f"# Results: {suite.name}",
        "",
        suite.description,
        "",
        f"Protocol v{meta.get('protocol', '?')}, lm-eval {meta.get('lm_eval', '?')}, {suite.num_fewshot}-shot. "
        "Values are the primary metric of each task with their standard error, from the "
        "latest run of each model.",
        "",
    ]
    if with_base:
        parts += [f"> {BASE_FORMAT_NOTE}", ""]
    warnings = consistency_warnings(rows)
    if warnings:
        parts += ["> **Warnings**", ">"] + [f"> - {w}" for w in warnings] + [""]
    parts += [markdown_table(suite, rows), ""]
    if tokens_png:
        parts += ["## Score against tokens seen", "", f"![]({tokens_png.name})", ""]
    if params_png:
        parts += ["## Score against non-embedding parameters", "", f"![]({params_png.name})", ""]
    out = reports_dir / f"{stem}.md"
    out.write_text("\n".join(parts))
    return out


def build_report(suite_name, results_dir=RESULTS_DIR, reports_dir=REPORTS_DIR, registry=None, suites_dir=SUITES_DIR):
    registry = registry or load_registry()
    suite = load_suite(suite_name, suites_dir)
    rows_all = collect(suite, registry, results_dir)
    if not rows_all:
        raise SystemExit(f"No results for suite {suite.name!r}. Run `petal-eval run {suite.name} MODEL` first.")
    reports_dir.mkdir(parents=True, exist_ok=True)
    views = [
        ("private", rows_all),
        ("public", [r for r in rows_all if r["model"].group != "mini" or r["model"].public]),
    ]
    written = []
    for suffix, view_rows in views:
        for variant in ("with_base", "without_base"):
            rows = (
                [r for r in view_rows if r["model"].name != BASE_MODEL_NAME]
                if variant == "without_base"
                else view_rows
            )
            if not rows:
                continue
            target = reports_dir / suffix / variant
            target.mkdir(parents=True, exist_ok=True)
            has_base = any(r["model"].name == BASE_MODEL_NAME for r in rows)
            written.append(write_report(suite, rows, target, f"{suite.name}_{suffix}", with_base=has_base))
    return written[0] if written else None
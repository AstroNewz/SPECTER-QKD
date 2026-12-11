import csv
import json
from os.path import relpath
from pathlib import Path
from urllib.parse import quote


def read_summary(results: Path) -> dict:
    return json.loads((results / "summary.json").read_text(encoding="utf-8"))


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _abstract(summary: dict) -> str:
    distances = summary["qkd"]["test_distances_km"]
    scores = summary["classifier"]
    return (
        "SPECTER-QKD simulates decoy-state BB84 and E91 over fiber and free-space links, "
        "fingerprints thermal drift and Eve attacks, and applies four NIST SP 800-22 tests "
        "to modeled quantum random number generators. "
        f"On held-out fiber runs from {min(distances)} to {max(distances)} km, gradient boosting reached "
        f"ROC AUC **{scores['fingerprinter']['roc_auc']:.3f}** compared with "
        f"**{scores['static']['roc_auc']:.3f}** for a static QBER alarm."
    )


def _classifier_results(summary: dict, data_link: str, figures_link: str) -> str:
    scores = summary["classifier"]
    static, boost = scores["static"], scores["fingerprinter"]
    matched = scores["fingerprinter_at_static_fpr"]
    lines = [
        "### Eve detection",
        "",
        f"Seed `{summary['settings']['seed']}`. {scores['test_windows']:,} held-out windows across "
        f"{summary['qkd']['test_runs_per_protocol']:,} BB84 traces. [Window scores]({data_link}/classifier_scores.csv)",
        "",
        "| Detector | Alarm threshold | ROC AUC | Eve recall | False-positive rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, threshold, metrics in (
        ("Static QBER", f"{static['threshold']:.0%}", static),
        ("Gradient boosting", f"{boost['threshold']:.2f}", boost),
    ):
        lines.append(f"| {label} | {threshold} | {metrics['roc_auc']:.3f} | "
                     f"{metrics['true_positive_rate']:.1%} | {metrics['false_positive_rate']:.1%} |")
    static_fp, static_tp = static["confusion"][0][1], static["confusion"][1][1]
    boost_fp, boost_tp = boost["confusion"][0][1], boost["confusion"][1][1]
    lines.extend([
        "",
        f"At up to {static['false_positive_rate']:.1%} false positives, the gradient-boosted ROC gives "
        f"{matched['true_positive_rate']:.1%} Eve recall. Five-regime accuracy was "
        f"{scores['regime_accuracy']:.1%}. [Full metrics]({data_link}/summary.json)",
        "",
        f"![ROC and fixed-threshold confusion matrices]({figures_link}/classifier_comparison.png)",
        "",
        f"*At the marked thresholds, gradient boosting detects {boost_tp:,} Eve windows with {boost_fp:,} "
        f"false alarms, compared with {static_tp:,} detections and {static_fp:,} false alarms for static QBER.*",
    ])
    return "\n".join(lines)


def _link_results(summary: dict, results: Path, data_link: str, figures_link: str) -> str:
    series = read_table(results / "time_series.csv")
    alarm = summary["classifier"]["static"]["threshold"]
    thermal = sum(float(row["bb84_qber"]) >= alarm for row in series
                  if row["regime"] == "thermal" and row["bb84_qber"])
    bell = [float(row["e91_s"]) for row in series if row["regime"] == "intercept_resend" and row["e91_s"]]
    below_local = sum(s < 2 for s in bell)
    km = summary["qkd"]["illustrated_distance_km"]
    link_caption = f"At {km} km, thermal drift triggers the QBER alarm in {thermal} windows"
    if bell:
        link_caption += f" and {below_local} of {len(bell)} intercept-resend windows fall below the local CHSH bound"
    quiet_rates = sorted((int(row["distance_km"]), float(row["rate_per_gate"]))
                         for row in read_table(results / "key_rates.csv")
                         if row["regime"] == "quiet" and row.get("rate_per_gate"))
    rate_caption = "The lower panel marks zero-rate estimates on the distance grid."
    if len(quiet_rates) >= 2:
        (near_km, near_rate), (far_km, far_rate) = quiet_rates[0], quiet_rates[-1]
        rate_caption = (f"The quiet-link estimate is {near_rate:.3g} secret bits per gate at {near_km} km "
                        f"and {far_rate:.3g} at {far_km} km.")

    return "\n".join([
        "### Optical link diagnostics",
        "",
        f"![BB84 QBER and E91 CHSH by window]({figures_link}/qber_chsh.png)",
        "",
        f"*{link_caption}.* [Window data]({data_link}/time_series.csv)",
        "",
        f"![Decoy-state BB84 rate by fiber distance]({figures_link}/secret_key_rate.png)",
        "",
        f"*{rate_caption}* [Pooled decoy estimates]({data_link}/key_rates.csv)",
    ])


def _qrng_results(summary: dict, data_link: str) -> str:
    settings, qrng = summary["settings"], summary["qrng"]
    labels = {
        "hadamard": "Hadamard measurement", "vacuum": "Vacuum quadrature",
        "biased_vacuum": "Offset vacuum digitizer", "pcg64": "PCG64", "lcg_low_bit": "Alternating LCG low bit",
    }
    stream_count = settings["qrng_streams"]
    lines = [
        "### Randomness tests",
        "",
        f"{stream_count:,} streams per source, {settings['qrng_bits']:,} bits per stream. Tests use "
        f"α = {qrng['alpha']:g}. The IID lower bound uses {qrng['min_entropy_confidence']:.0%} confidence. "
        f"[Per-stream p-values]({data_link}/qrng.csv)",
        "",
        "| Source or control | Passed all four tests | Median IID bound (bits/bit) |",
        "| --- | ---: | ---: |",
    ]
    for family, result in qrng["families"].items():
        lines.append(f"| {labels[family]} | {result['streams_passing_all']:,}/{stream_count:,} | "
                     f"{result['median_iid_min_entropy']:.4f} |")
    return "\n".join(lines)


def refresh_readme(readme: Path, results: Path, assets: Path) -> None:
    summary = read_summary(results)
    data_link = quote(Path(relpath(results, readme.parent)).as_posix())
    figures_link = quote(Path(relpath(assets, readme.parent)).as_posix())
    sections = {
        "abstract": _abstract(summary),
        "results": "\n\n".join((_classifier_results(summary, data_link, figures_link),
                                _link_results(summary, results, data_link, figures_link),
                                _qrng_results(summary, data_link))),
    }
    original = readme.read_text(encoding="utf-8")
    text = original
    for name, body in sections.items():
        opening = f"<!-- benchmark:{name} -->"
        closing = f"<!-- /benchmark:{name} -->"
        if text.count(opening) != 1 or text.count(closing) != 1:
            raise ValueError(f"Expected one {name} block in {readme}")
        start = text.index(opening) + len(opening)
        stop = text.index(closing, start)
        text = f"{text[:start]}\n\n{body}\n\n{text[stop:]}"
    if text != original:
        readme.write_text(text, encoding="utf-8", newline="\n")

# SPECTER-QKD

<!-- benchmark:abstract -->

SPECTER-QKD simulates decoy-state BB84 and E91 over fiber and free-space links, fingerprints thermal drift and Eve attacks, and applies four NIST SP 800-22 tests to modeled quantum random number generators. On held-out fiber runs from 10 to 100 km, gradient boosting reached ROC AUC **0.984** compared with **0.607** for a static QBER alarm.

<!-- /benchmark:abstract -->

**Ishan Narayan Shukla**, Department of Computer Science & Engineering, IIIT Manipur

## Architecture

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 26, "rankSpacing": 29, "padding": 8}}}%%
flowchart TD
    source["protocols.py<br/>BB84 pulses, E91 pairs"] -->|Traveling photon states| link["channel_models.py<br/>Loss, drift and detection"]
    eve["adversaries.py<br/>Eve models"] -.->|State or click response| link
    source -->|Alice data and settings| trace["BB84 and E91 event traces"]
    link -->|Bob clicks| trace
    trace --> post["protocols.py<br/>Sifting, CHSH and decoys<br/>Cascade and Toeplitz"]
    trace -->|Public BB84 telemetry| ml["drift_classifier.py<br/>Causal features and scoring"]
    post -->|Protocol and key statistics| results["benchmark.py<br/>CSV tables and JSON"]
    ml -->|Held-out window scores| results
    qrng["qrng_certifier.py<br/>QRNG and SP 800-22"] -->|P-values and IID bound| results
    results --> figures["plotting.py<br/>Diagnostic PNGs"]
```

## Run and verify

Run from the repository root in an active Python 3.10+ environment.

```sh
pip install -r requirements.txt
pip install -e .
pytest -q
python scripts/run_simulation.py --seed 1729 --results-dir results
python scripts/generate_figures.py --results-dir results --assets-dir assets --readme README.md
```

```text
...................                                                      [100%]
19 passed in 3.90s
Seed 1729 saved 100 runs per protocol to results.
Saved figures to assets.
Rendered benchmark text in README.md.
```

The summary records the distance grids, gate and window counts, seed, and package versions. The `--readme` flag rebuilds the abstract, result tables, and figure captions from the saved artifacts. [Run configuration](results/summary.json)

## Benchmark results

<!-- benchmark:results -->

### Eve detection

Seed `1729`. 1,600 held-out windows across 100 BB84 traces. [Window scores](results/classifier_scores.csv)

| Detector | Alarm threshold | ROC AUC | Eve recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Static QBER | 11% | 0.607 | 36.4% | 15.0% |
| Gradient boosting | 0.50 | 0.984 | 95.8% | 5.6% |

At up to 15.0% false positives, the gradient-boosted ROC gives 99.2% Eve recall. Five-regime accuracy was 89.8%. [Full metrics](results/summary.json)

![ROC and fixed-threshold confusion matrices](assets/classifier_comparison.png)

*At the marked thresholds, gradient boosting detects 920 Eve windows with 36 false alarms, compared with 349 detections and 96 false alarms for static QBER.*

### Optical link diagnostics

![BB84 QBER and E91 CHSH by window](assets/qber_chsh.png)

*At 30 km, thermal drift triggers the QBER alarm in 4 windows and 16 of 16 intercept-resend windows fall below the local CHSH bound.* [Window data](results/time_series.csv)

![Decoy-state BB84 rate by fiber distance](assets/secret_key_rate.png)

*The quiet-link estimate is 0.0263 secret bits per gate at 10 km and 0.000197 at 100 km.* [Pooled decoy estimates](results/key_rates.csv)

### Randomness tests

100 streams per source, 65,536 bits per stream. Tests use α = 0.01. The IID lower bound uses 99% confidence. [Per-stream p-values](results/qrng.csv)

| Source or control | Passed all four tests | Median IID bound (bits/bit) |
| --- | ---: | ---: |
| Hadamard measurement | 96/100 | 0.9819 |
| Vacuum quadrature | 96/100 | 0.9816 |
| Offset vacuum digitizer | 0/100 | 0.7761 |
| PCG64 | 95/100 | 0.9819 |
| Alternating LCG low bit | 0/100 | 0.9855 |

<!-- /benchmark:results -->

## Measurement choices

- **Held-out runs.** The classifier uses public settings, clicks, and disclosed bits from the current completed window and its recent history. Training and evaluation use different traces and fiber distances. A static alarm uses only the current window's disclosed QBER. [Telemetry](src/specter_qkd/drift_classifier.py)
- **Optical links.** Fiber loss uses dB/km. Free-space loss combines atmospheric extinction with Gaussian beam capture. Both paths feed the same polarization and detector model with dark counts, hold-off, and random double-click assignment. Select free space with `Channel(path=FreeSpace())`. [Channel models](src/specter_qkd/channel_models.py)
- **QKD.** BB84 estimates a single-photon yield and error bound from signal, weak-decoy, and vacuum counts. E91 uses matched Z settings for key bits, matched X settings for phase errors, and four setting pairs for CHSH. Both apply Cascade and Toeplitz after public sampling. [Decoy-state analysis](https://doi.org/10.1103/PhysRevA.72.012326) · [E91](https://doi.org/10.1103/PhysRevLett.67.661)
- **Eve regimes.** Intercept-resend changes the prepared state. Photon-number splitting changes the mix of forwarded photon counts in BB84. The blinding model changes click rates by receiver setting. [Eve models](src/specter_qkd/adversaries.py)
- **Security assumptions.** CHSH uses observed coincidences and assumes fair sampling. Finite-window estimates fluctuate around the ideal values. The decoy plot uses asymptotic estimates under characterized-detector assumptions, which the setting-selective blinding model violates. A composable key claim requires authentication and finite-key bounds. [Protocol implementation](src/specter_qkd/protocols.py)
- **Randomness.** Monobit, runs, spectral DFT, and approximate entropy follow NIST SP 800-22 Rev. 1a. The IID confidence bound tracks marginal bias, so an alternating stream can score well on it. The offline tests include parity from published photon counts. Hardware certification requires an entropy-source assessment. [SP 800-22](https://doi.org/10.6028/NIST.SP.800-22r1a) · [SP 800-90B](https://doi.org/10.6028/NIST.SP.800-90B) · [Photon-count fixture](tests/data/README.md)

## Citation and license

SPECTER-QKD is released under MIT. The photon-count fixture carries the source dataset's CC BY 4.0 license. [Citation](CITATION.cff) · [MIT license](LICENSE) · [Fixture attribution](tests/data/README.md)

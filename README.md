# SPECTER-QKD

Adversarial quantum channel simulator with ML-assisted eavesdropper and thermal drift fingerprinting. It benchmarks decoy-state BB84 and entanglement-based E91 over lossy optical links and evaluates simulated quantum random number generators with selected NIST SP 800-22 tests.

**Ishan Narayan Shukla** · Department of Computer Science & Engineering, IIIT Manipur

## Reproduce the benchmark

From the repository root in an active Python 3.10+ environment, run

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
python scripts/run_simulation.py --seed 1729
python scripts/generate_figures.py
```

The checked-in run uses 262,144 gates per trace and 16,384 gates per telemetry window. Training uses fiber distances from 15 to 95 km in 10 km steps. Evaluation uses independent runs from 10 to 100 km in 10 km steps, with two runs per distance and regime for each protocol. The seed, parameters, and reference package versions are recorded with the results. [Run configuration and metrics](results/summary.json)

Both scripts accept `--results-dir`. The figure script reads the saved tables and accepts `--assets-dir` for the 300 DPI PNGs. Use `--help` for run-size and QRNG options.

## Seed 1729 results

### Attack fingerprinting

The static score is disclosed QBER. The gradient-boosted score adds the estimated probabilities of intercept–resend, photon-number splitting (PNS), and detector blinding. The test set contains 1,600 windows from 100 held-out BB84 runs. [Window-level scores](results/classifier_scores.csv)

| Detector | Alarm threshold | ROC AUC | Eve recall | False-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Static QBER | 11% | 0.607 | 36.4% | 15.0% |
| Gradient-boosted fingerprinter | 0.50 | 0.984 | 95.8% | 5.6% |

At the static detector's 15.0% false-positive rate, the fingerprinter's ROC gives 99.2% recall. At its fixed threshold, it treated 84 of the 92 thermal windows that crossed the QBER alarm as benign. Five-regime accuracy was 89.8%. [Metrics and confusion matrices](results/summary.json)

![ROC and binary confusion matrices for static QBER and gradient boosting](assets/classifier_comparison.png)

### QKD diagnostics

At 30 km in the first replicate, E91 yielded coincidence-conditioned `|S|` of 2.809 in the quiet regime and 1.235 under intercept–resend. The upper panel uses disclosed, non-vacuum BB84 detections. The lower panel uses separate E91 traces at the same gate cadence. [Protocol runs](results/qkd_runs.csv) · [Window counts](results/time_series.csv)

![Windowed BB84 QBER and E91 CHSH estimates at 30 km](assets/qber_chsh.png)

Pooling the quiet BB84 replicates gave asymptotic estimates of 0.0263 secret bits per emitted gate at 10 km and 0.000197 at 100 km. The blinding regime also gave positive estimates at several distances. Its setting-dependent response violates the characterized-detector assumptions behind the rate formula. [Pooled decoy estimates](results/key_rates.csv)

![Pooled asymptotic decoy-state BB84 rates and zero-rate cases by fiber distance](assets/secret_key_rate.png)

### QRNG verification

Each source produced 100 seeded streams of 65,536 bits. The four tests use a per-stream significance level of 0.01. The table counts streams clearing all four and reports the median lower confidence bound on IID min-entropy at 99% confidence. [Per-stream results](results/qrng.csv)

| Source or control | Cleared all four tests | Median IID bound (bits/bit) |
| --- | ---: | ---: |
| Hadamard measurement | 96/100 | 0.9819 |
| Vacuum quadrature | 96/100 | 0.9816 |
| Offset vacuum digitizer | 0/100 | 0.7761 |
| PCG64 | 95/100 | 0.9819 |
| Alternating LCG low bit | 0/100 | 0.9855 |

All four per-test pass proportions and uniformity checks cleared their thresholds for Hadamard, vacuum, and PCG64. The alternating control's balanced bit counts give it a high IID bound. Runs, DFT, and approximate entropy each rejected every alternating stream. Hardware entropy-source validation requires physical measurements and an assessment of dependence. [Batch statistics](results/summary.json) · [NIST SP 800-90B](https://doi.org/10.6028/NIST.SP.800-90B)

The offline test suite also checks a fixed parity stream from published photon-number measurements. [Fixture and provenance](tests/data/README.md)

## Models and measurement

- The fiber model applies attenuation in dB/km and coupling loss. The free-space model adds atmospheric extinction and finite-aperture capture of a Gaussian beam. Both support time-varying polarization retardance, independent detector dark counts, hold-off, and random assignment of double clicks. Pass `Channel(path=FreeSpace())` to either simulator to change the optical path. [Channel models](src/specter_qkd/channel_models.py)
- BB84 draws Poisson photon counts at signal, weak-decoy, and vacuum intensities. The rate calculation uses matched-basis gains and disclosed errors to estimate a single-photon yield and error bound. It is an asymptotic plug-in calculation based on observed frequencies. [Ma et al.](https://doi.org/10.1103/PhysRevA.72.012326)
- E91 uses an ideal singlet source with Alice local and Bob behind the modeled link. The matched Z settings supply sifted bits, the X settings estimate phase errors, and four setting pairs supply CHSH correlations. Coincidence postselection assumes fair sampling. [Ekert](https://doi.org/10.1103/PhysRevLett.67.661)
- Both protocols discard the public sample, reconcile with Cascade-style parity checks, verify agreement with an independent Toeplitz tag, and subtract the disclosed parity and tag bits from the privacy-amplification budget. The saved results contain counts and agreement indicators. Composable key claims require authenticated signaling, validated detector assumptions, and finite-key bounds. [Protocol implementation](src/specter_qkd/protocols.py)
- Eve's models cover random-basis measurement and resend, preferential forwarding of multiphoton pulses, and a setting-selective detector response under blinding. E91's ideal source emits a single traveling photon per pair, which leaves the PNS model inactive. Some attack runs also carry thermal excursions. [Eve models](src/specter_qkd/adversaries.py)
- The classifier uses public settings, registered clicks, and disclosed calibration bits. Features include basis-resolved QBER, basis click bias, and relative weak-decoy gain. Inference uses the current completed window and up to four preceding windows in the same run. Run labels, distance, and undisclosed key bits are withheld from the model. [Telemetry and scoring](src/specter_qkd/drift_classifier.py)
- The QRNG models sample Hadamard outcomes and digitize Gaussian vacuum quadratures. `assess_stream` accepts binary vectors and reports monobit, runs, spectral DFT, and approximate entropy p-values plus a Clopper–Pearson IID min-entropy bound. [Verifier](src/specter_qkd/qrng_certifier.py) · [NIST SP 800-22 Rev. 1a](https://doi.org/10.6028/NIST.SP.800-22r1a)

## License and citation

Released under the MIT license. Use the citation metadata when referring to the simulator or benchmark. [License](LICENSE) · [Citation](CITATION.cff)

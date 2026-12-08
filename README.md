# Electrical Fault and Cyber-Attack Detection in a SCADA Network

Machine-learning system that tells **normal operation**, **electrical faults** and **cyber attacks** apart in a power transmission system, using synchrophasor (PMU) measurements and relay logs. Built as the term project for the Artificial Intelligence course at Sakarya University of Applied Sciences (SUBU), Electrical-Electronics Engineering, Fall 2026.

![Live demo](figures/demo_ekran.png)

## The problem

In a SCADA-controlled grid, a breaker that suddenly opens can mean a real short circuit, a planned maintenance operation, or an attacker who sent a false trip command. The operator sees the same alarm in all three cases. This project asks whether a model can make that distinction from the physical measurements alone.

## Dataset

We use the **MSU-ORNL Power System Dataset (multiclass)** created by Mississippi State University and Oak Ridge National Laboratory. It contains 78,377 samples from a two-generator, four-relay test bed (4 PMUs × 29 measurements + 12 log columns) covering 37 scenarios, which we grouped into six classes:

| Group | Scenarios | Samples | Main class |
|---|---|---|---|
| Normal operation | 41 | 4,405 | Normal |
| Natural fault | 1–6 | 15,000 | Electrical |
| Line maintenance | 13–14 | 3,309 | Electrical |
| Data injection | 7–12 | 9,582 | Attack |
| Remote tripping command | 15–20 | 8,737 | Attack |
| Relay setting change | 21–30, 35–40 | 37,344 | Attack |

The data is **not included** in this repository. Download "Power System Datasets → multiclass" from [Tommy Morris's ICS datasets page](https://sites.google.com/a/uah.edu/tommy-morris-uah/ics-data-sets) and extract the 15 ARFF files into `data/multiclass/`.

## Approach

**Staged diagnosis.** The model answers three questions of increasing difficulty: (1) is anything happening, (2) is it electrical or an attack, (3) which of the six groups is it. For stage 3 the demo also shows the two most likely groups.

**Physics-based features.** From the raw measurements we compute 54 features per sample: voltage and current unbalance, negative/zero-sequence ratios, per-unit voltage and current, frequency deviation and its rate of change, impedance angle, relay status, open-line flags and the current difference across each line.

**Honest testing.** Neighbouring samples from the same recording are almost identical, so a random train/test split lets the model memorise instead of learn. All reported scores use **file-based cross-validation** (`GroupKFold`, 5 folds): the model is always tested on recording files it has never seen. File 15 was held out entirely for the live demo.

## Results

Accuracy and macro-F1 on unseen files:

| Model | Stage 1 (Normal / Event) | Stage 2 (3 classes) | Stage 3 (6 groups) |
|---|---|---|---|
| **Random Forest** | **97.8%** (0.90) | **69.4%** (0.67) | **48.4%** (0.41) |
| MLP (64-32) | 93.4% (0.79) | 56.2% (0.58) | 38.6% (0.36) |
| k-Nearest Neighbours | 96.3% | 70.0% | 48.2% |
| Decision Tree | 96.8% | 67.5% | 46.7% |
| Gradient Boosting | 96.6% | 60.5% | 44.1% |
| Logistic Regression | 84.3% | 46.3% | 37.2% |

- With a random split the same Random Forest scores 69.3% on stage 3. The gap to 48.4% is memorisation, which is why we report the file-based numbers.
- In stage 3, the correct group is among the model's top two guesses 67.5% of the time.
- A single prediction takes about 10 ms, fast enough for live monitoring.
- Voltage and current unbalance are the most important features. Relay setting change attacks, for example, leave a small but consistent voltage unbalance on relay R3.

| | |
|---|---|
| ![Random split vs file-based test](figures/rf_ezber_vs_ogrenme.png) | ![Algorithm comparison](figures/algoritma_karsilastirma.png) |
| ![Stage 1 confusion matrix](figures/rf_asama1_karmasiklik.png) | ![Feature importance](figures/rf_ozellik_onemi.png) |

**Limitation.** Telling attacks from real faults is only partly possible from physical measurements: many attacks are designed to look exactly like a fault. Network-side data (command logs, packet timing) would be the natural next step.

## Running it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                    # install dependencies
uv run python src/veri_oku.py              # read the 15 ARFF files -> data/birlesik_veri.csv
uv run python src/ozellikler.py            # compute the 54 features -> data/ozellikler.csv
uv run python src/model_rf.py              # Random Forest, 3 stages, figures
uv run python src/model_mlp.py             # MLP, learning curves, RF vs MLP
uv run python src/ek_analizler.py          # train and save demo models -> modeller/
uv run python src/algoritma_karsilastirma.py
uv run streamlit run demo.py               # live demo at http://localhost:8501
```

`matlab/grafikler.m` produces the dataset overview figures in MATLAB from `data/birlesik_veri.csv`.

## Repository layout

```
src/          data loading, feature engineering, models, analyses
demo.py       Streamlit live demo (demo_cekirdek.py holds its logic)
matlab/       MATLAB figures for the dataset overview
figures/      all generated figures
sonuclar/     result tables (CSV)
belgeler/     project report and presentation (Turkish)
```

## Reference

S. Pan, T. Morris, U. Adhikari, "Developing a Hybrid Intrusion Detection System Using Data Mining for Power Systems," *IEEE Transactions on Smart Grid*, 2015. doi:10.1109/TSG.2015.2409775

## Authors

Mert Kop and Tülin Tuğçe Sütlüoğlu, Sakarya University of Applied Sciences. Course instructor: Prof. Dr. Raşit Köker.

---

## Türkçe özet

Bu proje, SUBÜ Elektrik-Elektronik Mühendisliği Yapay Zekâ dersi için hazırlanan dönem ödevidir. MSU-ORNL güç sistemi veri setindeki PMU ölçümlerinden normal işletmeyi, elektriksel arızayı ve siber saldırıyı ayırt eden bir sistem geliştirdik.

Ham ölçümlerden 54 fiziksel özellik çıkardık (gerilim ve akım dengesizliği, empedans açısı, frekans sapması gibi). Teşhisi üç aşamada yaptık: olay var mı, olay elektriksel mi yoksa saldırı mı, olay altı gruptan hangisi. Modeli her zaman hiç görmediği kayıt dosyalarında test ettik, çünkü rastgele bölmede model öğrenmek yerine ezberliyor.

Random Forest olay tespitinde %97,8 doğruluğa ulaştı ve altı algoritma arasında en dengeli sonucu verdi. Sonuçlar, canlı teşhis koyan bir Streamlit demosuyla sunuldu. Rapor ve sunum `belgeler/` klasöründe.

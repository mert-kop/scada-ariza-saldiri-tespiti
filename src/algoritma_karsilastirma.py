# algoritma_karsilastirma.py
# Görevi: Random Forest ve MLP'ye ek olarak 4 yaygın algoritmayı aynı dürüst testle
# (dosya bazlı 5 kat) denemek ve 6 modeli tek tabloda ve tek grafikte karşılaştırmak.

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

# --- 1) Veriyi oku (önceki dosyalarla aynı) ---
oz = pd.read_csv("data/ozellikler.csv")
oz["olay"] = oz["olay_var"].map({0: "Normal", 1: "Olay"})
ETIKET_SUTUNLARI = ["dosya", "marker", "grup", "ana_sinif", "olay_var", "olay"]
X = oz.drop(columns=ETIKET_SUTUNLARI)
dosyalar = oz["dosya"]
ASAMALAR = [("Aşama 1", "olay"), ("Aşama 2", "ana_sinif"), ("Aşama 3", "grup")]

# --- 2) Denenecek yeni modeller (ad -> model) ---
# Ölçeğe duyarlı olanların (lojistik regresyon, kNN) önüne ölçekleyici ekliyoruz.
MODELLER = {
    "Lojistik regresyon": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Tek karar ağacı": DecisionTreeClassifier(class_weight="balanced", random_state=0),
    "k-En yakın komşu": make_pipeline(
        StandardScaler(), KNeighborsClassifier(n_neighbors=15, n_jobs=-1)),
    "Gradient boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
}

# --- 3) Her model x her aşama için dürüst test ---
satirlar = []
for model_adi, model in MODELLER.items():
    for asama_adi, hedef in ASAMALAR:
        y = oz[hedef]
        tahmin = cross_val_predict(model, X, y, groups=dosyalar, cv=GroupKFold(n_splits=5))
        satirlar.append({"model": model_adi, "asama": asama_adi,
                         "dogruluk": accuracy_score(y, tahmin),
                         "macro_f1": f1_score(y, tahmin, average="macro")})
        print(f"{model_adi:20s} {asama_adi}: %{satirlar[-1]['dogruluk']*100:.1f} "
              f"(macro-F1 {satirlar[-1]['macro_f1']:.2f})")

# --- 4) Random Forest ve MLP sonuçlarını önceki dosyaların çıktılarından ekle ---
rf = pd.read_csv("sonuclar/rf_sonuclar.csv")
mlp = pd.read_csv("sonuclar/mlp_sonuclar.csv")
for i, (asama_adi, _) in enumerate(ASAMALAR):          # i = 0, 1, 2 (tablodaki satır sırası)
    satirlar.append({"model": "MLP (sinir ağı)", "asama": asama_adi,
                     "dogruluk": mlp.loc[i, "mlp_durust_dogruluk"],
                     "macro_f1": mlp.loc[i, "mlp_durust_macro_f1"]})
    satirlar.append({"model": "Random Forest", "asama": asama_adi,
                     "dogruluk": rf.loc[i, "durust_dogruluk"],
                     "macro_f1": rf.loc[i, "durust_macro_f1"]})

tablo = pd.DataFrame(satirlar)

# --- 5) Rapor için okunur tablo: satırlar model, sütunlar aşama ---
tablo["metin"] = [f"%{d*100:.1f} ({f:.2f})" for d, f in zip(tablo["dogruluk"], tablo["macro_f1"])]
okunur = tablo.pivot(index="model", columns="asama", values="metin")   # Excel'deki pivot tablo
f1_tablosu = tablo.pivot(index="model", columns="asama", values="macro_f1")
okunur = okunur.loc[f1_tablosu["Aşama 3"].sort_values().index]     # en iyi model en altta
okunur.to_csv("sonuclar/algoritma_karsilastirma.csv")
print("\nDogruluk (macro-F1):")
print(okunur.to_string())

# --- 6) Grafik: her aşama için modellerin macro-F1'i, Random Forest vurgulu ---
fig, eksenler = plt.subplots(1, 3, figsize=(12, 4))
for ax, (asama_adi, _) in zip(eksenler, ASAMALAR):
    degerler = f1_tablosu[asama_adi].sort_values()               # küçükten büyüğe
    renkler = ["#257de0" if ad == "Random Forest" else "#c4c4c4" for ad in degerler.index]
    cubuklar = ax.barh(degerler.index, degerler.values, color=renkler, height=0.7)
    ax.bar_label(cubuklar, labels=[f"{d:.2f}".replace(".", ",") for d in degerler.values],
                 padding=3, fontsize=9, color="#191919")
    ax.set_title(asama_adi, loc="left", color="#191919")
    ax.set_xlim(0, 1.08)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for kenar in ["top", "right", "bottom"]:
        ax.spines[kenar].set_visible(False)
fig.suptitle("6 algoritmanın dürüst test macro-F1 değeri (1 = mükemmel)",
             x=0.01, ha="left", color="#191919")
fig.tight_layout()
fig.savefig("figures/algoritma_karsilastirma.png", dpi=150)
plt.close(fig)
print("\nKaydedildi: sonuclar/algoritma_karsilastirma.csv ve figures/algoritma_karsilastirma.png")
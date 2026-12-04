# model_mlp.py
# Görevi: Yapay sinir ağı (MLP) modelini 3 aşamada eğitmek ve
#   (A) eğitim sırasında loss/doğruluk eğrilerini çizmek,
#   (B) Random Forest ile aynı dürüst testi (dosya bazlı 5 kat) yapıp karşılaştırmak.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, f1_score, log_loss

GRAFIK_KLASORU = Path("figures")
SONUC_KLASORU = Path("sonuclar")
EPOCH_SAYISI = 30                 # ağ, eğitim verisinin tamamını 30 kez görecek
EGRI_TEST_DOSYALARI = [13, 14, 15]  # eğriler için: bu 3 dosya test, kalan 12 dosya eğitim

# --- 1) Veriyi oku (model_rf.py ile aynı) ---
oz = pd.read_csv("data/ozellikler.csv")
oz["olay"] = oz["olay_var"].map({0: "Normal", 1: "Olay"})
ETIKET_SUTUNLARI = ["dosya", "marker", "grup", "ana_sinif", "olay_var", "olay"]
X = oz.drop(columns=ETIKET_SUTUNLARI).to_numpy()   # sadece sayılar (tablo başlıkları olmadan)
dosyalar = oz["dosya"].to_numpy()

ASAMALAR = [
    ("asama1", "olay", "Aşama 1: Sorun var mı?"),
    ("asama2", "ana_sinif", "Aşama 2: Elektriksel / Saldırı"),
    ("asama3", "grup", "Aşama 3: Ayrıntılı tür"),
]


# --- 2) Bir MLP'yi epoch epoch eğiten fonksiyon ---
def mlp_egit(X_egitim, y_egitim, X_test=None, y_test=None):
    """MLP'yi EPOCH_SAYISI tur eğitir. Test verisi verilirse her turdan sonra
    eğitim ve test için loss ve doğruluğu kaydeder (eğri çizmek için)."""
    # Ölçekleme: her özelliği ortalaması 0, standart sapması 1 olacak şekilde ayarlar.
    # Ölçekleyici SADECE eğitim verisinden öğrenir; test verisine aynı ayar uygulanır.
    olcekleyici = StandardScaler().fit(X_egitim)
    Xe = olcekleyici.transform(X_egitim)

    # Az görülen sınıflara daha büyük ağırlık (Random Forest'taki class_weight="balanced")
    agirlik = compute_sample_weight("balanced", y_egitim)

    # 54 girdi -> 64 nöron -> 32 nöron -> sınıf sayısı kadar çıktı
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=0.001,
                        batch_size=256, random_state=42)
    siniflar = np.unique(y_egitim)
    gecmis = []
    for epoch in range(1, EPOCH_SAYISI + 1):
        mlp.partial_fit(Xe, y_egitim, sample_weight=agirlik, classes=siniflar)  # 1 tur eğitim
        if X_test is not None:
            Xt = olcekleyici.transform(X_test)
            gecmis.append({
                "epoch": epoch,
                "egitim_loss": log_loss(y_egitim, mlp.predict_proba(Xe), labels=mlp.classes_),
                "test_loss": log_loss(y_test, mlp.predict_proba(Xt), labels=mlp.classes_),
                "egitim_dogruluk": accuracy_score(y_egitim, mlp.predict(Xe)),
                "test_dogruluk": accuracy_score(y_test, mlp.predict(Xt)),
            })
    return olcekleyici, mlp, pd.DataFrame(gecmis)


def egri_ciz(gecmis, baslik, dosya_adi):
    """Solda loss, sağda doğruluk: mavi = eğitim, turuncu = test (görülmemiş dosyalar)."""
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ad, olcek in [(sol, "loss", 1), (sag, "dogruluk", 100)]:
        ax.plot(gecmis["epoch"], gecmis[f"egitim_{ad}"] * olcek, color="#257de0",
                linewidth=2, label="Eğitim (12 dosya)")
        ax.plot(gecmis["epoch"], gecmis[f"test_{ad}"] * olcek, color="#f47230",
                linewidth=2, label="Test (görülmemiş 3 dosya)")
        ax.set_xlabel("Epoch (veriyi kaçıncı görüşü)", color="#666666")
        ax.grid(color="#e5e5e5", linewidth=0.8)
        for kenar in ["top", "right"]:
            ax.spines[kenar].set_visible(False)
    sol.set_title("Loss (hata) — düşmesi iyi", loc="left", color="#191919")
    sag.set_title("Doğruluk (%) — yükselmesi iyi", loc="left", color="#191919")
    sol.legend(frameon=False)
    fig.suptitle(f"MLP eğitim eğrileri — {baslik}", x=0.01, ha="left", color="#191919")
    fig.tight_layout()
    fig.savefig(GRAFIK_KLASORU / dosya_adi, dpi=150)
    plt.close(fig)


# --- 3) Her aşama için: (A) eğriler, (B) dürüst test ---
sonuclar = []
for kisa_ad, hedef, baslik in ASAMALAR:
    y = oz[hedef].to_numpy()
    print(f"\n{baslik}")

    # (A) Eğriler: 12 dosya eğitim, 3 dosya test
    test_mi = np.isin(dosyalar, EGRI_TEST_DOSYALARI)
    _, _, gecmis = mlp_egit(X[~test_mi], y[~test_mi], X[test_mi], y[test_mi])
    egri_ciz(gecmis, baslik, f"mlp_{kisa_ad}_egriler.png")
    son = gecmis.iloc[-1]
    print(f"  Egri (son epoch): egitim %{son.egitim_dogruluk*100:.1f}, test %{son.test_dogruluk*100:.1f}")

    # (B) Dürüst test: Random Forest ile birebir aynı 5 katlı dosya bölmesi
    tahmin = np.empty(len(y), dtype=object)        # tahminler buraya yazılacak (şimdilik boş)
    for egitim_idx, test_idx in GroupKFold(n_splits=5).split(X, y, groups=dosyalar):
        olcekleyici, mlp, _ = mlp_egit(X[egitim_idx], y[egitim_idx])
        tahmin[test_idx] = mlp.predict(olcekleyici.transform(X[test_idx]))

    dogruluk = accuracy_score(y, tahmin)
    f1 = f1_score(y, tahmin, average="macro")
    print(f"  Durust test: %{dogruluk*100:.1f} (macro-F1 {f1:.2f})")
    sonuclar.append({"asama": baslik, "mlp_durust_dogruluk": round(dogruluk, 3),
                     "mlp_durust_macro_f1": round(f1, 3)})

tablo = pd.DataFrame(sonuclar)
tablo.to_csv(SONUC_KLASORU / "mlp_sonuclar.csv", index=False)

# --- 4) Random Forest ile karşılaştırma grafiği ---
rf = pd.read_csv(SONUC_KLASORU / "rf_sonuclar.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
x = np.arange(len(tablo))
g = 0.36
c1 = ax.bar(x - g / 2 - 0.01, rf["durust_dogruluk"] * 100, g, color="#257de0", label="Random Forest")
c2 = ax.bar(x + g / 2 + 0.01, tablo["mlp_durust_dogruluk"] * 100, g, color="#00b894", label="MLP (sinir ağı)")
for c in (c1, c2):
    ax.bar_label(c, labels=[f"%{d:.0f}" for d in c.datavalues], padding=3, fontsize=10, color="#191919")
ax.set_xticks(x, ["Aşama 1\nSorun var mı?", "Aşama 2\nElektriksel / Saldırı", "Aşama 3\nAyrıntılı tür"])
ax.set_ylabel("Dürüst test doğruluğu (%)", color="#666666")
ax.set_ylim(0, 110)
ax.set_title("Random Forest ve MLP karşılaştırması (görülmemiş dosyalar)", loc="left", color="#191919")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for kenar in ["top", "right", "left"]:
    ax.spines[kenar].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(GRAFIK_KLASORU / "rf_vs_mlp.png", dpi=150)
plt.close(fig)
print("\nKaydedildi: sonuclar/mlp_sonuclar.csv ve figures/ klasoru")
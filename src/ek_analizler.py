# ek_analizler.py
# Görevi:
#   1) Demo için 3 aşamanın son Random Forest modellerini eğitip dosyaya kaydetmek
#      (dosya 15 hiç kullanılmıyor; demo onu oynatacak)
#   2) Eğitim süresini ve tek satır tahmin süresini ölçmek
#   3) Aşama 3 için ilk-2 doğruluğunu hesaplamak (dürüst test)
#   4) Özellik önemi grafiğini çizmek ("sonucu en çok ne etkiliyor?")

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, top_k_accuracy_score

GRAFIK_KLASORU = Path("figures")
MODEL_KLASORU = Path("modeller")
MODEL_KLASORU.mkdir(exist_ok=True)
DEMO_DOSYASI = 15                    # demo bu dosyanın satırlarını oynatacak

# --- Veriyi oku (önceki dosyalarla aynı) ---
oz = pd.read_csv("data/ozellikler.csv")
oz["olay"] = oz["olay_var"].map({0: "Normal", 1: "Olay"})
ETIKET_SUTUNLARI = ["dosya", "marker", "grup", "ana_sinif", "olay_var", "olay"]
X = oz.drop(columns=ETIKET_SUTUNLARI)
dosyalar = oz["dosya"]
ASAMALAR = [("asama1", "olay"), ("asama2", "ana_sinif"), ("asama3", "grup")]

demo_mu = dosyalar == DEMO_DOSYASI          # her satır için: demo dosyasından mı? (Doğru/Yanlış)
X_egitim, X_demo = X[~demo_mu], X[demo_mu]


def yeni_model():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  n_jobs=-1, random_state=42)


# ===== 1 ve 2) Son modelleri eğit, kaydet, süreleri ölç =====
print("1) Demo modelleri (dosya 1-14 ile egitim, dosya 15 demo icin ayrildi)")
for kisa_ad, hedef in ASAMALAR:
    y = oz[hedef]

    baslangic = time.perf_counter()                    # kronometreyi başlat
    model = yeni_model().fit(X_egitim, y[~demo_mu])
    egitim_suresi = time.perf_counter() - baslangic     # geçen süre (saniye)

    # Tek satır tahmin süresi: demo dosyasından 200 satırı TEK TEK tahmin et, ortalamasını al
    model.set_params(n_jobs=1)                          # tek satır için paralel çalışmaya gerek yok
    baslangic = time.perf_counter()
    for i in range(200):
        model.predict(X_demo.iloc[[i]])
    tek_satir_ms = (time.perf_counter() - baslangic) / 200 * 1000

    demo_dogruluk = accuracy_score(y[demo_mu], model.predict(X_demo))
    joblib.dump(model, MODEL_KLASORU / f"rf_{kisa_ad}.joblib", compress=3)
    print(f"  {kisa_ad}: egitim {egitim_suresi:.1f} sn, tek satir tahmin {tek_satir_ms:.1f} ms, "
          f"dosya 15 dogrulugu %{demo_dogruluk*100:.1f}")

# Demo, özellik sütunlarının sırasını bilmeli: listeyi de kaydet
joblib.dump(list(X.columns), MODEL_KLASORU / "ozellik_sutunlari.joblib")


# ===== 3) İlk-2 doğruluğu (Aşama 3, dürüst test) =====
print("\n2) Asama 3 ilk-2 dogrulugu (durust test, 15 dosyanin hepsi)")
y = oz["grup"]
olasiliklar = cross_val_predict(yeni_model(), X, y, groups=dosyalar,
                                cv=GroupKFold(n_splits=5), method="predict_proba")
siniflar = np.unique(y)                 # olasılık sütunlarının sırası: alfabetik sınıf adları
ilk1 = top_k_accuracy_score(y, olasiliklar, k=1, labels=siniflar)
ilk2 = top_k_accuracy_score(y, olasiliklar, k=2, labels=siniflar)
print(f"  En olasi tahmin dogru  : %{ilk1*100:.1f}")
print(f"  Ilk 2 tahminden biri dogru: %{ilk2*100:.1f}")


# ===== 4) Özellik önemi (Aşama 3 modeli) =====
# Aynı türden özellikleri (ör. R1..R4 gerilim dengesizliği) tek çubukta topluyoruz.
OKUNUR_AD = {
    "V_dengesizlik": "Gerilim faz dengesizliği", "I_dengesizlik": "Akım faz dengesizliği",
    "V_pu": "Gerilim seviyesi (pu)", "I_pu": "Akım seviyesi (pu)",
    "Z_aci": "Empedans açısı", "akim_farki": "Hattın iki ucu akım farkı",
    "I0_I1": "Sıfır bileşen akım oranı (I0/I1)", "I2_I1": "Negatif bileşen akım oranı (I2/I1)",
    "F_sapma": "Frekans sapması", "dFdt": "Frekans değişim hızı (dF/dt)",
    "durum_bayragi": "PMU durum bayrağı", "hat_acik": "Hat açık bayrağı",
    "V2_V1": "Negatif bileşen gerilim oranı (V2/V1)", "V0_V1": "Sıfır bileşen gerilim oranı (V0/V1)",
}
model = joblib.load(MODEL_KLASORU / "rf_asama3.joblib")
onem = pd.Series(model.feature_importances_, index=X.columns)     # 54 özelliğin önemi
tur = [ad.split("_", 1)[1] for ad in X.columns]    # "R1_V_dengesizlik" -> "V_dengesizlik"
tur_onemi = onem.groupby(tur).sum().sort_values()  # aynı türleri topla, küçükten büyüğe sırala
tur_onemi.index = [OKUNUR_AD[t] for t in tur_onemi.index]

fig, ax = plt.subplots(figsize=(8.5, 5.5))
cubuklar = ax.barh(tur_onemi.index, tur_onemi.values * 100, color="#257de0", height=0.7)
ax.bar_label(cubuklar, labels=[f"%{d:.1f}" for d in cubuklar.datavalues],
             padding=3, fontsize=9, color="#191919")
ax.set_xlabel("Önem (%) — toplam %100", color="#666666")
ax.set_title("Ayrıntılı tür tespitinde hangi ölçüm ne kadar etkili? (Random Forest)",
             loc="left", color="#191919")
ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for kenar in ["top", "right", "left"]:
    ax.spines[kenar].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(GRAFIK_KLASORU / "rf_ozellik_onemi.png", dpi=150)
plt.close(fig)

print("\n3) Ozellik turlerinin onemi (Asama 3):")
print((tur_onemi[::-1] * 100).round(1).to_string())
print("\nKaydedildi: modeller/ klasoru ve figures/rf_ozellik_onemi.png")
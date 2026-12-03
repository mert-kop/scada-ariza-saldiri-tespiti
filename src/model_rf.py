# model_rf.py
# Görevi: Random Forest modelini 3 aşamada eğitip iki şekilde test etmek:
#   - Rastgele bölme  : aynı kayıttan satırlar hem eğitime hem teste düşer (ezber riski)
#   - Dürüst test     : model, test ettiği dosyayı eğitimde hiç görmez (GroupKFold)
# Sonuçları tablo olarak kaydeder, karmaşıklık matrislerini ve karşılaştırma grafiğini çizer.

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # grafikleri ekrana değil dosyaya çiz
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

GRAFIK_KLASORU = Path("figures")
SONUC_KLASORU = Path("sonuclar")
GRAFIK_KLASORU.mkdir(exist_ok=True)
SONUC_KLASORU.mkdir(exist_ok=True)

# --- 1) Veriyi oku, özellikleri (X) ve dosya numaralarını ayır ---
oz = pd.read_csv("data/ozellikler.csv")
oz["olay"] = oz["olay_var"].map({0: "Normal", 1: "Olay"})
ETIKET_SUTUNLARI = ["dosya", "marker", "grup", "ana_sinif", "olay_var", "olay"]
X = oz.drop(columns=ETIKET_SUTUNLARI)
dosyalar = oz["dosya"]

# --- 2) Üç aşama: (kısa ad, hedef sütun, başlık, sınıfların sırası) ---
ASAMALAR = [
    ("asama1", "olay", "Aşama 1: Sistemde sorun var mı?",
     ["Normal", "Olay"]),
    ("asama2", "ana_sinif", "Aşama 2: Elektriksel olay mı, saldırı mı?",
     ["Normal", "Elektriksel olay", "Saldiri"]),
    ("asama3", "grup", "Aşama 3: Ayrıntılı tür",
     ["Normal", "Dogal ariza", "Hat bakimi",
      "Veri enjeksiyonu", "Uzaktan acma komutu", "Role ayari bozma"]),
]

# Grafiklerde Türkçe karakterli görünen adlar
GORUNEN_AD = {"Dogal ariza": "Doğal arıza", "Hat bakimi": "Hat bakımı",
              "Saldiri": "Saldırı", "Uzaktan acma komutu": "Uzaktan açma",
              "Role ayari bozma": "Röle ayarı bozma", "Veri enjeksiyonu": "Veri enjeksiyonu"}


def yeni_model():
    # class_weight="balanced": az görülen sınıflara (ör. Normal, %5,6) daha çok önem ver
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  n_jobs=-1, random_state=42)


def karmasiklik_ciz(gercek, tahmin, siniflar, baslik, dosya_adi):
    """Satırları %'ye çevrilmiş karmaşıklık matrisi: her satır, o gerçek sınıfın
    yüzde kaçının hangi sınıf olarak tahmin edildiğini gösterir."""
    cm = confusion_matrix(gercek, tahmin, labels=siniflar, normalize="true") * 100
    adlar = [GORUNEN_AD.get(s, s) for s in siniflar]
    renk = LinearSegmentedColormap.from_list(
        "mavi", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    boyut = 3.2 + 1.0 * len(siniflar)
    fig, ax = plt.subplots(figsize=(boyut, boyut * 0.85))
    ax.imshow(cm, cmap=renk, vmin=0, vmax=100)
    for i in range(len(siniflar)):
        for j in range(len(siniflar)):
            ax.text(j, i, f"%{cm[i, j]:.0f}", ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > 55 else "#191919")
    ax.set_xticks(range(len(adlar)), adlar, rotation=30, ha="right")
    ax.set_yticks(range(len(adlar)), adlar)
    ax.set_xlabel("Yapay zekanın tahmini", color="#666666")
    ax.set_ylabel("Gerçek durum", color="#666666")
    ax.set_title(baslik, loc="left", fontsize=12, color="#191919")
    # hücreler arasında beyaz ince boşluk
    ax.set_xticks([x - 0.5 for x in range(1, len(adlar))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(adlar))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for kenar in ax.spines.values():
        kenar.set_visible(False)
    fig.tight_layout()
    fig.savefig(GRAFIK_KLASORU / dosya_adi, dpi=150)
    plt.close(fig)


# --- 3) Her aşama için iki test ---
sonuclar = []
for kisa_ad, hedef, baslik, siniflar in ASAMALAR:
    y = oz[hedef]
    print(f"\n{baslik}")

    # (a) Rastgele bölme: %80 eğitim, %20 test
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = yeni_model().fit(X_egitim, y_egitim)
    rastgele_dogruluk = accuracy_score(y_test, model.predict(X_test))

    # (b) Dürüst test: 15 dosya 5 gruba bölünür; her turda 3 dosya test, 12 dosya eğitim
    tahmin = cross_val_predict(yeni_model(), X, y, groups=dosyalar, cv=GroupKFold(n_splits=5))
    durust_dogruluk = accuracy_score(y, tahmin)
    durust_f1 = f1_score(y, tahmin, average="macro")

    print(f"  Rastgele bolme dogrulugu : %{rastgele_dogruluk*100:.1f}")
    print(f"  Durust test dogrulugu    : %{durust_dogruluk*100:.1f}  (macro-F1 {durust_f1:.2f})")

    karmasiklik_ciz(y, tahmin, siniflar, f"{baslik}\nRandom Forest, dürüst test",
                    f"rf_{kisa_ad}_karmasiklik.png")
    sonuclar.append({"asama": baslik, "rastgele_dogruluk": rastgele_dogruluk,
                     "durust_dogruluk": durust_dogruluk, "durust_macro_f1": durust_f1})

# --- 4) Sonuç tablosunu kaydet ---
tablo = pd.DataFrame(sonuclar)
tablo.to_csv(SONUC_KLASORU / "rf_sonuclar.csv", index=False)

# --- 5) "Ezber mi, öğrenme mi?" grafiği ---
fig, ax = plt.subplots(figsize=(8, 4.5))
x = range(len(tablo))
genislik = 0.36
cubuk1 = ax.bar([i - genislik / 2 - 0.01 for i in x], tablo["rastgele_dogruluk"] * 100,
                genislik, color="#f47230", label="Rastgele bölme (ezber riski)")
cubuk2 = ax.bar([i + genislik / 2 + 0.01 for i in x], tablo["durust_dogruluk"] * 100,
                genislik, color="#257de0", label="Dürüst test (görülmemiş dosyalar)")
for cubuklar in (cubuk1, cubuk2):
    ax.bar_label(cubuklar, labels=[f"%{d:.0f}" for d in cubuklar.datavalues],
                 padding=3, fontsize=10, color="#191919")
ax.set_xticks(list(x), ["Aşama 1\nSorun var mı?", "Aşama 2\nElektriksel / Saldırı",
                        "Aşama 3\nAyrıntılı tür"])
ax.set_ylabel("Doğruluk (%)", color="#666666")
ax.set_ylim(0, 110)
ax.set_title("Ezber mi, öğrenme mi? Random Forest doğruluğu", loc="left", color="#191919")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
ax.set_axisbelow(True)
for kenar in ["top", "right", "left"]:
    ax.spines[kenar].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.tight_layout()
fig.savefig(GRAFIK_KLASORU / "rf_ezber_vs_ogrenme.png", dpi=150)
plt.close(fig)

print("\nSonuclar kaydedildi: sonuclar/rf_sonuclar.csv ve figures/ klasoru")
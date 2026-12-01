# veri_oku.py
# Görevi: 15 ARFF dosyasını okuyup tek bir tabloda birleştirmek,
# her satıra anlaşılır etiketler eklemek ve sonucu kaydetmek.

from pathlib import Path          # dosya ve klasör yollarıyla çalışmak için
from scipy.io import arff         # ARFF dosyalarını okumak için
import pandas as pd               # tablo (DataFrame) işlemleri için
import numpy as np                # sayısal işlemler (burada inf saymak için)

# --- 1) Dosyaların yeri ---
VERI_KLASORU = Path("data/multiclass")
CIKTI_DOSYASI = Path("data/birlesik_veri.csv")


# --- 2) Senaryo numarasını anlaşılır bir gruba çeviren fonksiyon ---
def senaryo_grubu(no):
    if no == 41:
        return "Normal"
    if 1 <= no <= 6:
        return "Dogal ariza"
    if no in (13, 14):
        return "Hat bakimi"
    if 7 <= no <= 12:
        return "Veri enjeksiyonu"
    if 15 <= no <= 20:
        return "Uzaktan acma komutu"
    return "Role ayari bozma"      # geri kalanlar: 21-30 ve 35-40


# --- 3) Grubu, 3 sınıflı ana etikete çeviren fonksiyon ---
def ana_sinif(grup):
    if grup == "Normal":
        return "Normal"
    if grup in ("Dogal ariza", "Hat bakimi"):
        return "Elektriksel olay"
    return "Saldiri"


# --- 4) Bütün dosyaları sırayla oku ---
parcalar = []                                  # her dosyanın tablosu buraya eklenecek
for dosya_no in range(1, 16):                  # 1, 2, ..., 15
    yol = VERI_KLASORU / f"data{dosya_no} Sampled Scenarios.csv.arff"
    veri, _ = arff.loadarff(yol)               # dosyayı oku
    tablo = pd.DataFrame(veri)                 # pandas tablosuna çevir

    # Empedans sütunları dosyada metin olarak kayıtlı (içlerinde "inf" var).
    # Bunları sayıya çeviriyoruz.
    for sutun in ["R1-PA:Z", "R2-PA:Z", "R3-PA:Z", "R4-PA:Z"]:
        tablo[sutun] = tablo[sutun].str.decode("ascii").astype(float)

    # Senaryo numarası da metin; tam sayıya çeviriyoruz.
    tablo["marker"] = tablo["marker"].str.decode("ascii").astype(int)

    # Her satırın hangi dosyadan geldiğini yaz (dürüst test bunu kullanacak).
    tablo["dosya"] = dosya_no

    parcalar.append(tablo)
    print(f"data{dosya_no}: {len(tablo)} satir")

# --- 5) Parçaları alt alta birleştir ---
df = pd.concat(parcalar, ignore_index=True)

# --- 6) Etiket sütunlarını ekle ---
df["grup"] = df["marker"].apply(senaryo_grubu)
df["ana_sinif"] = df["grup"].apply(ana_sinif)
df["olay_var"] = (df["grup"] != "Normal").astype(int)   # 0 = normal, 1 = olay

# --- 7) Kontrol çıktıları ---
print("\nToplam:", df.shape[0], "satir,", df.shape[1], "sutun")
print("Bos (eksik) deger:", df.isna().sum().sum())
print("Sonsuz (inf) deger:", np.isinf(df.select_dtypes("number")).sum().sum())
print("\nGruplara gore satir sayisi:")
print(df["grup"].value_counts())
print("\nAna siniflara gore satir sayisi:")
print(df["ana_sinif"].value_counts())

# --- 8) Kaydet ---
df.to_csv(CIKTI_DOSYASI, index=False)
print("\nKaydedildi:", CIKTI_DOSYASI)
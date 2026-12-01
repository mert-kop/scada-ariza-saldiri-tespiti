# ozellikler.py
# Görevi: Ham PMU ölçümlerinden, bir elektrik mühendisinin arızaya bakarken
# kullanacağı "fiziksel" özellikleri hesaplamak.

import pandas as pd
import numpy as np

GIRDI_DOSYASI = "data/birlesik_veri.csv"
CIKTI_DOSYASI = "data/ozellikler.csv"
ROLELER = ["R1", "R2", "R3", "R4"]
EPS = 1e-6          # sıfıra bölmeyi önlemek için çok küçük bir sayı


def dengesizlik(a, b, c):
    """Üç faz değerinin ne kadar dengesiz olduğu: (en büyük - en küçük) / ortalama"""
    uc_faz = pd.concat([a, b, c], axis=1)
    return (uc_faz.max(axis=1) - uc_faz.min(axis=1)) / (uc_faz.mean(axis=1) + EPS)


df = pd.read_csv(GIRDI_DOSYASI)
oz = pd.DataFrame()   # özellikler bu boş tabloya eklenecek

for r in ROLELER:
    # Ham ölçümleri anlaşılır isimlerle değişkenlere alalım
    va, vb, vc = df[f"{r}-PM1:V"], df[f"{r}-PM2:V"], df[f"{r}-PM3:V"]    # faz gerilimleri
    ia, ib, ic = df[f"{r}-PM4:I"], df[f"{r}-PM5:I"], df[f"{r}-PM6:I"]    # faz akımları
    v1, v2, v0 = df[f"{r}-PM7:V"], df[f"{r}-PM8:V"], df[f"{r}-PM9:V"]    # pozitif, negatif, sıfır bileşen gerilim
    i1, i2, i0 = df[f"{r}-PM10:I"], df[f"{r}-PM11:I"], df[f"{r}-PM12:I"] # pozitif, negatif, sıfır bileşen akım

    # 1) Faz dengesizlikleri (simetrik arızada küçük, faz-toprak arızasında büyük)
    oz[f"{r}_V_dengesizlik"] = dengesizlik(va, vb, vc)
    oz[f"{r}_I_dengesizlik"] = dengesizlik(ia, ib, ic)

    # 2) Simetrili bileşen oranları (faz-toprak arızasının parmak izi: I0/I1 yükselir)
    oz[f"{r}_V2_V1"] = v2 / (v1 + EPS)
    oz[f"{r}_V0_V1"] = v0 / (v1 + EPS)
    oz[f"{r}_I2_I1"] = i2 / (i1 + EPS)
    oz[f"{r}_I0_I1"] = i0 / (i1 + EPS)

    # 3) Per-unit gerilim ve akım: o dosyanın tipik (medyan) değerine göre oran.
    #    Dosyalar arasında yük farklı olduğu için mutlak değer yerine oran kullanıyoruz.
    oz[f"{r}_V_pu"] = v1 / df.groupby("dosya")[f"{r}-PM7:V"].transform("median")
    oz[f"{r}_I_pu"] = i1 / df.groupby("dosya")[f"{r}-PM10:I"].transform("median")

    # 4) Frekans sapması, frekans değişim hızı, empedans açısı, röle durum bayrağı
    oz[f"{r}_F_sapma"] = df[f"{r}:F"] - 60.0
    oz[f"{r}_dFdt"] = df[f"{r}:DF"]
    oz[f"{r}_Z_aci"] = df[f"{r}-PA:ZH"]
    oz[f"{r}_durum_bayragi"] = (df[f"{r}:S"] != 0).astype(int)   # PMU durum kelimesi: 0 değilse bir uyarı biti açık

    # 5) Hat açık mı? (akım yok -> empedans sonsuz)
    oz[f"{r}_hat_acik"] = np.isinf(df[f"{r}-PA:Z"]).astype(int)

# 6) Aynı hattın iki ucundaki akım farkı (L1: R1-R2, L2: R3-R4).
#    Gerçek bir arızada iki uç tutarlı davranır; sahte veride tutarsızlık olabilir.
def akim_farki(uc1, uc2):
    return (uc1 - uc2).abs() / (uc1 + uc2 + EPS)

oz["L1_akim_farki"] = akim_farki(df["R1-PM10:I"], df["R2-PM10:I"])
oz["L2_akim_farki"] = akim_farki(df["R3-PM10:I"], df["R4-PM10:I"])

# Çok uç değerleri sınırla (sıfıra yakın bölmelerden gelen dev sayılar modeli bozmasın)
oz = oz.replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1e3, 1e3)

# Etiketleri ve dosya numarasını özelliklerin yanına ekle
for sutun in ["dosya", "marker", "grup", "ana_sinif", "olay_var"]:
    oz[sutun] = df[sutun]

print("Ozellik sayisi:", oz.shape[1] - 5)
print(oz.describe().T.head(15).round(3))
oz.to_csv(CIKTI_DOSYASI, index=False)
print("Kaydedildi:", CIKTI_DOSYASI)
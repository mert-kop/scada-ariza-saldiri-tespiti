# demo_cekirdek.py
# Demonun arayüzden bağımsız kısmı: veri ve model okuma, tek satır teşhisi, şema çizimi.
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
DEMO_DOSYASI = 15
ROLELER = ["R1", "R2", "R3", "R4"]
AKIM_ESIGI = 5.0   # A; bunun altında akım ve sonsuz empedans varsa kesici "açık" gösterilir

AD = {
    "Normal": "Normal", "Olay": "Olay var", "Elektriksel olay": "Elektriksel olay",
    "Saldiri": "Saldırı", "Dogal ariza": "Doğal arıza", "Hat bakimi": "Hat bakımı",
    "Veri enjeksiyonu": "Veri enjeksiyonu", "Uzaktan acma komutu": "Uzaktan açma komutu",
    "Role ayari bozma": "Röle ayarı bozma",
}
SENARYOLAR = ["Normal", "Dogal ariza", "Hat bakimi", "Veri enjeksiyonu",
              "Uzaktan acma komutu", "Role ayari bozma", "Karisik"]


def veri_yukle():
    """15 numaralı dosyanın özelliklerini, ham akımlarını ve üç modeli okur."""
    oz = pd.read_csv(KOK / "data" / "ozellikler.csv")
    akim_sutunlari = [f"{r}-PM{k}:I" for r in ROLELER for k in (4, 5, 6)]
    ham = pd.read_csv(KOK / "data" / "birlesik_veri.csv", usecols=akim_sutunlari)
    if len(oz) != len(ham):
        raise ValueError("ozellikler.csv ile birlesik_veri.csv satır sayıları farklı. "
                         "veri_oku.py ve ozellikler.py'yi yeniden çalıştırın.")
    for r in ROLELER:
        oz[f"{r}_akim_A"] = ham[[f"{r}-PM{k}:I" for k in (4, 5, 6)]].mean(axis=1)
    demo = oz[oz["dosya"] == DEMO_DOSYASI].reset_index(drop=True)
    sutunlar = joblib.load(KOK / "modeller" / "ozellik_sutunlari.joblib")
    modeller = [joblib.load(KOK / "modeller" / f"rf_asama{i}.joblib") for i in (1, 2, 3)]
    for m in modeller:
        m.set_params(n_jobs=1)
    return demo, sutunlar, modeller


def satir_havuzu(demo, senaryo):
    """Seçilen senaryonun satır numaraları. Karışık modda sıra sabit tohumla karıştırılır."""
    if senaryo == "Karisik":
        return np.random.default_rng(42).permutation(len(demo))
    return np.flatnonzero((demo["grup"] == senaryo).to_numpy())


def teshis(demo, i, sutunlar, modeller):
    """Tek satır için üç aşamanın olasılıkları (büyükten küçüğe)."""
    x = demo.iloc[[i]][sutunlar]
    sonuc = []
    for m in modeller:
        p = m.predict_proba(x)[0]
        sira = np.argsort(p)[::-1]
        sonuc.append([(str(m.classes_[j]), float(p[j])) for j in sira])
    return sonuc


def kesici_acik(satir, r):
    return bool(satir[f"{r}_hat_acik"] == 1 and satir[f"{r}_akim_A"] < AKIM_ESIGI)


def sema_svg(satir):
    """G1 - BR1 == L1 == BR2 - orta bara (yük) - BR3 == L2 == BR4 - G2 (hatlar seri)."""
    koyu, yesil, kirmizi, gri = "#1f2933", "#1a7f4b", "#c62828", "#9aa5b1"
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 230" width="900" height="230" '
         'font-family="sans-serif" font-size="13">',
         '<rect width="900" height="230" rx="8" fill="#ffffff"/>']

    def cizgi(x1, x2, renk=koyu, kesik=False):
        d = ' stroke-dasharray="7 6"' if kesik else ""
        s.append(f'<line x1="{x1}" y1="100" x2="{x2}" y2="100" stroke="{renk}" stroke-width="3"{d}/>')

    def yazi(x, y, metin, renk=koyu, kalin=False):
        k = ' font-weight="bold"' if kalin else ""
        s.append(f'<text x="{x}" y="{y}" text-anchor="middle" fill="{renk}"{k}>{metin}</text>')

    for x, ad in ((45, "G1"), (855, "G2")):
        s.append(f'<circle cx="{x}" cy="100" r="25" fill="#ffffff" stroke="{koyu}" stroke-width="3"/>')
        yazi(x, 105, ad, kalin=True)
    for x in (120, 450, 780):
        s.append(f'<rect x="{x-4}" y="55" width="8" height="90" fill="{koyu}"/>')
    cizgi(70, 120); cizgi(780, 830)
    cizgi(120, 180); cizgi(390, 450); cizgi(450, 510); cizgi(720, 780)
    for ad, a, b, r1, r2 in (("L1", 180, 390, "R1", "R2"), ("L2", 510, 720, "R3", "R4")):
        acik = kesici_acik(satir, r1) or kesici_acik(satir, r2)
        cizgi(a, b, gri if acik else koyu, acik)
        yazi((a + b) / 2, 88, f"{ad} hattı", gri if acik else koyu)
    for x, r, br in ((180, "R1", "BR1"), (390, "R2", "BR2"), (510, "R3", "BR3"), (720, "R4", "BR4")):
        acik = kesici_acik(satir, r)
        renk = kirmizi if acik else yesil
        s.append(f'<rect x="{x-16}" y="84" width="32" height="32" rx="4" '
                 f'fill="{"#ffffff" if acik else renk}" stroke="{renk}" stroke-width="3"/>')
        if acik:
            s.append(f'<line x1="{x-9}" y1="91" x2="{x+9}" y2="109" stroke="{renk}" stroke-width="3"/>')
        yazi(x, 45, br, kalin=True)
        yazi(x, 140, f"{r}: {satir[f'{r}_akim_A']:.0f} A")
        yazi(x, 160, "AÇIK" if acik else "kapalı", renk, True)
    s.append(f'<line x1="450" y1="145" x2="450" y2="185" stroke="{koyu}" stroke-width="3"/>')
    s.append(f'<polygon points="440,183 460,183 450,200" fill="{koyu}"/>')
    yazi(450, 218, "Yük")
    s.append("</svg>")
    return "".join(s)

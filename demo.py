# demo.py
# Canlı demo: 15 numaralı dosyanın (eğitimde kullanılmadı) kayıtlarını satır satır oynatır.
# Çalıştırma:  streamlit run demo.py
import time
import pandas as pd
import streamlit as st

from demo_cekirdek import (AD, ROLELER, SENARYOLAR, veri_yukle, satir_havuzu, teshis,
                           sema_svg, kesici_acik)

st.set_page_config(page_title="SCADA Arıza ve Saldırı Tespiti", layout="wide")


@st.cache_resource(show_spinner="Veri ve modeller yükleniyor...")
def yukle():
    return veri_yukle()


try:
    demo, sutunlar, modeller = yukle()
except FileNotFoundError as hata:
    st.error(f"Dosya bulunamadı: {hata.filename}. Önce sırayla veri_oku.py, "
             "ozellikler.py ve ek_analizler.py çalıştırılmalı.")
    st.stop()

durum = st.session_state


def satiri_isle():
    """Sıradaki satırı teşhis eder, sayaçları ve tabloyu günceller."""
    havuz = satir_havuzu(demo, durum.senaryo)
    i = int(havuz[durum.konum % len(havuz)])
    satir = demo.iloc[i]
    s1, s2, s3 = teshis(demo, i, sutunlar, modeller)
    d1 = s1[0][0] == ("Olay" if satir["olay_var"] == 1 else "Normal")
    d3 = satir["grup"] in (s3[0][0], s3[1][0])
    durum.sayac["satir"] += 1
    durum.sayac["asama1"] += int(d1)
    durum.sayac["asama3"] += int(d3)
    durum.son = (satir, s1, s2, s3)
    durum.gecmis.insert(0, {
        "Sıra": durum.sayac["satir"], "Senaryo no": int(satir["marker"]),
        "Gerçek tür": AD[satir["grup"]], "Aşama 1": AD[s1[0][0]], "Aşama 2": AD[s2[0][0]],
        "Aşama 3 (1.)": AD[s3[0][0]], "Aşama 3 (2.)": AD[s3[1][0]],
        "İlk 2'de": "Evet" if d3 else "Hayır",
    })
    del durum.gecmis[10:]
    durum.son_zaman = time.monotonic()


def sifirla():
    durum.konum = 0
    durum.sayac = {"satir": 0, "asama1": 0, "asama3": 0}
    durum.gecmis = []
    satiri_isle()


def senaryo_sec(ad):
    durum.senaryo = ad
    durum.konum = 0
    satiri_isle()


def ilerle():
    durum.konum += 1
    satiri_isle()


def acik_kesiciye_atla():
    """Seçili senaryoda kesicinin açık göründüğü bir sonraki satıra gider."""
    havuz = satir_havuzu(demo, durum.senaryo)
    for adim in range(1, len(havuz) + 1):
        satir = demo.iloc[int(havuz[(durum.konum + adim) % len(havuz)])]
        if any(kesici_acik(satir, r) for r in ROLELER):
            durum.konum += adim
            satiri_isle()
            return


def baslat_durdur():
    durum.oynuyor = not durum.oynuyor
    durum.son_zaman = time.monotonic()


if "senaryo" not in durum:
    durum.senaryo = "Normal"
    durum.oynuyor = False
    sifirla()

st.title("SCADA Ağında Arıza ve Siber Saldırı Tespiti")
st.caption("PMU ölçümleri ve Random Forest · Kayıtlı verinin yeniden oynatılması · "
           "Dosya 15 eğitimde kullanılmadı")

for sutun, ad in zip(st.columns(len(SENARYOLAR)), SENARYOLAR):
    sutun.button({"Uzaktan acma komutu": "Uzaktan açma"}.get(ad, AD.get(ad, "Karışık")), key=f"s_{ad}", on_click=senaryo_sec, args=(ad,),
                 type="primary" if durum.senaryo == ad else "secondary", width="stretch")

k1, k2, k5, k3, k4 = st.columns([1, 1, 1, 1, 2])
k1.button("Durdur" if durum.oynuyor else "Başlat", on_click=baslat_durdur, width="stretch")
k2.button("Sonraki satır", on_click=ilerle, disabled=durum.oynuyor, width="stretch")
k5.button("Açık kesiciye atla", on_click=acik_kesiciye_atla, disabled=durum.oynuyor,
          width="stretch")
k3.button("Sayaçları sıfırla", on_click=sifirla, width="stretch")
hiz = k4.slider("Hız (satır/saniye)", 0.5, 5.0, 1.0, 0.5)


def canli_panel():
    if durum.oynuyor and time.monotonic() - durum.son_zaman >= 0.9 / hiz:
        ilerle()
    satir, s1, s2, s3 = durum.son

    sol, sag = st.columns([3, 2])
    with sol:
        st.subheader("Sistem şeması")
        st.image(sema_svg(satir), width="stretch")
        st.caption("Kesici durumu veri setinde ayrı bir sütun değildir; akım yaklaşık sıfır "
                   "ve görünen empedans sonsuz ise açık gösterilir.")
    with sag:
        st.subheader("Yapay zeka teşhisi")
        for baslik, s in (("1. Sorun var mı?", s1), ("2. Elektriksel mi, saldırı mı?", s2)):
            sinif, p = s[0]
            kutu = st.success if sinif == "Normal" else st.warning if sinif != "Saldiri" else st.error
            kutu(f"**{baslik}** {AD[sinif]} (%{p*100:.0f})")
        st.markdown("**3. Ayrıntılı tür: en olası iki tahmin**")
        for sinif, p in s3[:2]:
            st.progress(p, text=f"{AD[sinif]}: %{p*100:.0f}")
        gercek = satir["grup"]
        sonuc = ("ilk tahmin doğru" if gercek == s3[0][0]
                 else "ikinci tahmin doğru" if gercek == s3[1][0] else "ilk iki tahmin yanlış")
        st.info(f"Gerçek etiket: **{AD[gercek]}** (senaryo {int(satir['marker'])}) · "
                f"Aşama 3: {sonuc}")

    n = durum.sayac["satir"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Oynatılan satır", n)
    m2.metric("Aşama 1 doğru", f"{durum.sayac['asama1']} / {n}")
    m3.metric("Aşama 3 ilk 2'de doğru", f"{durum.sayac['asama3']} / {n}")
    st.dataframe(pd.DataFrame(durum.gecmis), hide_index=True, width="stretch")
    st.caption("Sayaçlar yalnızca ekranda oynatılan satırları gösterir; genel başarı ölçütü "
               "değildir. Satırlar seyrek örneklerdir, kesintisiz zaman serisi değildir. "
               "Per-unit referansı dosya 15'in tamamının medyanıdır.")


st.fragment(run_every=1 / hiz if durum.oynuyor else None)(canli_panel)()

% grafikler.m  (MATLAB R2025b)
% data/birlesik_veri.csv dosyasindan rapor ve sunum icin 4 grafik uretir.
% Kullanim: MATLAB'de "Current Folder" olarak repodaki matlab klasorunu secin,
% sonra komut penceresine "grafikler" yazin. Grafikler figures/ klasorune
% "matlab_" onekiyle kaydedilir.
clear; close all; clc

T = readtable(fullfile("..", "data", "birlesik_veri.csv"), "VariableNamingRule", "preserve");
fprintf("%d satir, %d sutun okundu\n", height(T), width(T));

anahtar = ["Normal","Dogal ariza","Hat bakimi","Veri enjeksiyonu", ...
           "Uzaktan acma komutu","Role ayari bozma"];
ad = ["Normal","Doğal arıza","Hat bakımı","Veri enjeksiyonu", ...
      "Uzaktan açma","Röle ayarı bozma"];
G = categorical(string(T.("grup")), anahtar, ad);

%% 1) Siniflara gore ornek sayisi
f = yeniSekil([900 450]);
n = countcats(G);
b = bar(categorical(ad, ad), n);
text(b.XEndPoints, b.YEndPoints, string(n), "HorizontalAlignment","center", ...
     "VerticalAlignment","bottom")
ylabel("Örnek sayısı"); title("Sınıflara göre örnek sayısı"); ylim([0 max(n)*1.12])
kaydet(f, "1_sinif_dagilimi")

%% 2) R1 pozitif bilesen gerilim ve akim (dosya medyanina gore per-unit)
% Not: aykiri degerler gosterilmiyor; olay anlari cogunlukla bu aykiri degerlerdedir.
Vpu = perUnit(T.("R1-PM7:V"),  T.("dosya"));
Ipu = perUnit(T.("R1-PM10:I"), T.("dosya"));
f = yeniSekil([1000 750]);
tiledlayout(2,1)
nexttile; boxchart(G, Vpu, "MarkerStyle","none"); ylabel("V_1 (pu)"); ylim([0.85 1.1])
title("R1 pozitif bileşen gerilimi (aykırı değerler gösterilmiyor)")
nexttile; boxchart(G, Ipu, "MarkerStyle","none"); ylabel("I_1 (pu)"); ylim([0 4])
title("R1 pozitif bileşen akımı (aykırı değerler gösterilmiyor)")
kaydet(f, "2_gerilim_akim")

%% 3) Simetrili bilesen oranlari
% Oranlar orneklerin cogunda sifir oldugu icin kutu grafigi yerine
% "esigi asan ornek yuzdesi" gosterilir.
V2V1 = T.("R1-PM8:V")  ./ (T.("R1-PM7:V")  + 1e-6);
I0I1 = T.("R1-PM12:I") ./ (T.("R1-PM10:I") + 1e-6);
grup = string(T.("grup"));
pV = zeros(1,6); pI = zeros(1,6);
for k = 1:6
    s = grup == anahtar(k);
    pV(k) = 100 * mean(V2V1(s) > 0.01);
    pI(k) = 100 * mean(I0I1(s) > 0.1);
end
f = yeniSekil([1000 750]);
tiledlayout(2,1)
nexttile; yuzdeCubuk(ad, pV, "R1: V_2/V_1 > 0,01 olan örnekler")
nexttile; yuzdeCubuk(ad, pI, "R1: I_0/I_1 > 0,1 olan örnekler")
kaydet(f, "3_simetrili_bilesenler")

%% 4) R-X duzleminde empedans (aci radyan)
Z = T.("R1-PA:Z"); aci = T.("R1-PA:ZH");
R = Z .* cos(aci);  X = Z .* sin(aci);
gecerli = isfinite(Z) & Z < 30;
rng(42)
f = yeniSekil([1100 650]);
tiledlayout(2,3, "TileSpacing","compact")
for k = 1:numel(ad)
    idx = find(gecerli & G == ad(k));
    idx = idx(randperm(numel(idx), min(1500, numel(idx))));
    nexttile; scatter(R(idx), X(idx), 6, "filled", "MarkerFaceAlpha", 0.3)
    title(ad(k)); xlabel("R (\Omega)"); ylabel("X (\Omega)")
    axis([-30 30 -30 30]); axis square; grid on
end
sgtitle("R1 görünen empedansı (|Z| < 30 \Omega, sınıf başına en çok 1500 örnek)")
kaydet(f, "4_empedans_RX")

disp("Bitti: figures klasorundeki matlab_*.png dosyalarina bakin.")

%% Yardimci fonksiyonlar
function y = perUnit(x, dosya)
    g = findgroups(dosya);
    med = splitapply(@median, x, g);
    y = x ./ med(g);
end

function f = yeniSekil(boyut)
    f = figure("Position", [100 100 boyut]);
    theme(f, "light")
end

function yuzdeCubuk(ad, p, baslik)
    b = bar(categorical(ad, ad), p);
    text(b.XEndPoints, b.YEndPoints, compose("%%%.1f", p), ...
         "HorizontalAlignment","center", "VerticalAlignment","bottom")
    ylabel("Örnek oranı (%)"); title(baslik); ylim([0 max(p)*1.25 + 0.1])
end

function kaydet(f, isim)
    exportgraphics(f, fullfile("..", "figures", "matlab_" + isim + ".png"), "Resolution", 200)
end
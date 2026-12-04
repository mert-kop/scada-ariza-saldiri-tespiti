% grafik3.m  (MATLAB R2025b) - 3. grafigin duzeltilmis hali
% Oranlar orneklerin cogunda sifir oldugu icin kutu grafigi yerine
% "esigi asan ornek yuzdesi" gosterilir.
clear; close all; clc
T = readtable("birlesik_veri.csv", "VariableNamingRule", "preserve");

anahtar = ["Normal","Dogal ariza","Hat bakimi","Veri enjeksiyonu", ...
           "Uzaktan acma komutu","Role ayari bozma"];
ad = ["Normal","Doğal arıza","Hat bakımı","Veri enjeksiyonu", ...
      "Uzaktan açma","Röle ayarı bozma"];
grup = string(T.("grup"));

V2V1 = T.("R1-PM8:V")  ./ (T.("R1-PM7:V")  + 1e-6);
I0I1 = T.("R1-PM12:I") ./ (T.("R1-PM10:I") + 1e-6);

pV = zeros(1,6); pI = zeros(1,6);
for k = 1:6
    s = grup == anahtar(k);
    pV(k) = 100 * mean(V2V1(s) > 0.01);
    pI(k) = 100 * mean(I0I1(s) > 0.1);
end

f = figure("Position", [100 100 1000 750]);
theme(f, "light")
tiledlayout(2,1)
nexttile; ciz(ad, pV, "R1: V_2/V_1 > 0,01 olan örnekler")
nexttile; ciz(ad, pI, "R1: I_0/I_1 > 0,1 olan örnekler")

if ~isfolder("matlab_grafikler"), mkdir("matlab_grafikler"); end
exportgraphics(f, fullfile("matlab_grafikler","3_simetrili_bilesenler.png"), "Resolution", 200)

function ciz(ad, p, baslik)
    b = bar(categorical(ad, ad), p);
    text(b.XEndPoints, b.YEndPoints, compose("%%%.1f", p), ...
         "HorizontalAlignment","center", "VerticalAlignment","bottom")
    ylabel("Örnek oranı (%)"); title(baslik); ylim([0 max(p)*1.25 + 0.1])
end

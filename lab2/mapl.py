import numpy as np
import matplotlib.pyplot as plt

P_bs, P_ue = 46, 24            
G_bs = 21                      
pen, im = 15, 1                
f = 1800                       #ггц
bw_ul, bw_dl = 10e6, 20e6      
nf_bs, nf_ue = 2.4, 6          
sinr_ul, sinr_dl = 4, 2        
mimo = 3                      
feeder = 2 + 0.4 + 0.5         # фидер + МШУ + джампер
S_all, S_mall = 100, 4         
sectors_k = 1.95               
h_bs, h_ms = 30, 1.5           

h_b, w, b, phi = 15, 20, 40, 30  # высота зданий, ширина улиц, расстояние между зданиями, угол


def rx_sens(nf, bw, sinr):
    return nf + (-174 + 10 * np.log10(bw)) + sinr          

sens_ue = rx_sens(nf_ue, bw_dl, sinr_dl)
sens_bs = rx_sens(nf_bs, bw_ul, sinr_ul)

mapl_dl = P_bs - feeder + G_bs + mimo - im - pen - sens_ue  
mapl_ul = P_ue - feeder + G_bs + mimo - im - pen - sens_bs 

def fspm(d):
    return 20 * np.log10(4 * np.pi * d * 1e3 * f * 1e6 / 3e8)

def uminlos(d, f=f):
    return 26 * np.log10(f / 1000) + 22.7 + 36.7 * np.log10(d * 1e3)

def cost231(d, clutter=0):                                
    A, B = 46.3, 33.9                                      
    a = 3.2 * np.log10(11.75 * h_ms) ** 2 - 4.97
    s_far = 44.9 - 6.55 * np.log10(f)
    s_near = (47.88 + 13.9 * np.log10(f) - 13.9 * np.log10(h_bs)) / np.log10(50)
    s = np.where(d >= 1, s_far, s_near)
    return A + B * np.log10(f) - 13.82 * np.log10(h_bs) - a + s * np.log10(d) + clutter

def walfish(d):                                             # NLOS, h_bs > h_b
    L0 = 32.44 + 20 * np.log10(f) + 20 * np.log10(d)
    L_ori = -10 + 0.354 * phi                               # 0 <= phi < 35
    L2 = (-16.9 - 10 * np.log10(w) + 10 * np.log10(f)
          + 20 * np.log10(h_b - h_ms) + L_ori)
    L11 = -18 * np.log10(1 + h_bs - h_b)
    kf = -4 + 0.7 * (f / 925 - 1)
    L1 = L11 + 54 + 18 * np.log10(d) + kf * np.log10(f) - 9 * np.log10(b)
    return np.where(L1 + L2 > 0, L0 + L1 + L2, L0)

d = np.linspace(0.005, 3, 3000)
plt.figure(figsize=(8, 5))
plt.plot(d, fspm(d), label='FSPM')
plt.plot(d, uminlos(d), label='UMiNLOS')
plt.plot(d, cost231(d), label='COST231 Hata')
plt.plot(d, walfish(d), label='Walfish-Ikegami (NLOS)')
plt.xlabel('Расстояние между приемником и передатчиком, км')
plt.ylabel('Потери сигнала, дБ')
plt.title('Потери сигнала по моделям, f = 1.8 ГГц')
plt.grid(); plt.legend()
plt.savefig('fig1_models.png', dpi=150)

plt.axhline(mapl_ul, color='b', lw=2, label=f'MAPL_UL = {mapl_ul:.1f} дБ')
plt.axhline(mapl_dl, color='g', lw=2, ls='--', label=f'MAPL_DL = {mapl_dl:.1f} дБ')
plt.title('Потери сигнала по моделям и MAPL, f = 1.8 ГГц')
plt.legend()
plt.savefig('fig2_models_mapl.png', dpi=150)

def radius(model, mapl):
    dd = np.linspace(0.001, 30, 300000)
    return np.interp(mapl, model(dd), dd)                   

rows = []
for name, model, S_zone in [
        ('Макросоты (COST231 Hata)', cost231, S_all),
        ('Микро/фемтосоты (UMiNLOS)', uminlos, S_mall)]:
    r_ul, r_dl = radius(model, mapl_ul), radius(model, mapl_dl)
    R = min(r_ul, r_dl)
    S_site = sectors_k * R ** 2
    N = int(np.ceil(S_zone / S_site))
    rows.append((name, r_ul, r_dl, R, S_site, N))

freqs = np.linspace(700, 3500, 100)
r_ul_f = [radius(lambda x: uminlos(x, fr), mapl_ul) * 1e3 for fr in freqs]
r_dl_f = [radius(lambda x: uminlos(x, fr), mapl_dl) * 1e3 for fr in freqs]
plt.figure(figsize=(8, 5))
plt.plot(freqs, r_ul_f, 'b', label='UL')
plt.plot(freqs, r_dl_f, 'g--', label='DL')
plt.xlabel('Несущая частота МГц')
plt.ylabel('Радиус соты (UMiNLOS), м')
plt.title('Радиус соты по модели UMiNLOS от частоты')
plt.grid(); plt.legend()
plt.savefig('fig3_uminlos_freq.png', dpi=150)

bws = np.linspace(1.4, 20, 100)
mapl_ul_bw = P_ue - feeder + G_bs + mimo - im - pen - rx_sens(nf_bs, bws * 1e6, sinr_ul)
mapl_dl_bw = P_bs - feeder + G_bs + mimo - im - pen - rx_sens(nf_ue, bws * 1e6, sinr_dl)
r_ul_bw = [radius(uminlos, m) * 1e3 for m in mapl_ul_bw]
r_dl_bw = [radius(uminlos, m) * 1e3 for m in mapl_dl_bw]
plt.figure(figsize=(8, 5))
plt.plot(bws, r_ul_bw, 'b', label='UL')
plt.plot(bws, r_dl_bw, 'g--', label='DL')
plt.xlabel('Ширина полосы, МГц')
plt.ylabel('Радиус соты (UMiNLOS), м')
plt.title('Радиус соты по модели UMiNLOS от ширины полосы')
plt.grid(); plt.legend()
plt.savefig('fig4_uminlos_bw.png', dpi=150)

print(f'RxSens UE = {sens_ue:.2f} дБм, RxSens BS = {sens_bs:.2f} дБм')
print(f'MAPL_UL = {mapl_ul:.2f} дБ, MAPL_DL = {mapl_dl:.2f} дБ\n')
for name, r_ul, r_dl, R, S_site, N in rows:
    print(name)
    print(f'  d_UL = {r_ul:.3f} км, d_DL = {r_dl:.3f} км, R = {R:.3f} км')
    print(f'  S одной БС = {S_site:.3f} км^2, нужно БС: {N}')
print('\nИтого БС:', sum(r[5] for r in rows))
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# --- Вариант 19 ---
A = 6
f = 15
phi = np.pi / 10

def y(t):
    return A * np.sin(2 * np.pi * f * t + phi)

# --- П.2: макс. частота и мин. fs ---
f_max = f
fs_min = 2 * f_max
print(f"Макс. частота: {f_max} Гц")
print(f"Мин. частота дискретизации: {fs_min} Гц")

# --- П.3–6: дискретизация при fs_min ---
fs = fs_min
T = 1 / fs
N = int(1 / T)
n = np.arange(N)
t_disc = n * T
y_disc = y(t_disc)

t_analog = np.linspace(0, 1, 2000)

# --- П.4: БПФ ---
Y = fft(y_disc)
freqs = fftfreq(N, T)
half = N // 2
freqs_half = freqs[:half]
amp = np.abs(Y[:half]) / N * 2

# --- П.6: память ---
mem = N * 8
print(f"Кол-во отсчетов: {N}, память: {mem} байт")

# --- Графики при fs_min ---
plt.figure(figsize=(10, 8))

plt.subplot(3, 1, 1)
plt.plot(t_analog, y(t_analog), 'b')
plt.title('Аналоговый сигнал (Вариант 19)')
plt.xlabel('Время t, с')
plt.ylabel('Амплитуда y(t)')
plt.grid()

plt.subplot(3, 1, 2)
plt.stem(t_disc, y_disc, basefmt=" ")
plt.plot(t_analog, y(t_analog), 'b--', alpha=0.3)
plt.title(f'Дискретизация, fs = {fs} Гц (мин. по Котельникову)')
plt.xlabel('Время t, с')
plt.ylabel('Амплитуда y[n]')
plt.grid()

plt.subplot(3, 1, 3)
plt.stem(freqs_half, amp, basefmt=" ")
plt.title('Амплитудный спектр (БПФ)')
plt.xlabel('Частота f, Гц')
plt.ylabel('Амплитуда')
plt.xlim(0, 25)
plt.grid()
plt.tight_layout()
plt.show()

# --- П.7: fs * 4 ---
fs4 = fs * 4
T4 = 1 / fs4
N4 = int(1 / T4)
n4 = np.arange(N4)
t4 = n4 * T4
y4 = y(t4)

Y4 = fft(y4)
freqs4 = fftfreq(N4, T4)
half4 = N4 // 2
amp4 = np.abs(Y4[:half4]) / N4 * 2

plt.figure(figsize=(10, 8))
plt.subplot(3, 1, 1)
plt.plot(t_analog, y(t_analog), 'b')
plt.title('Аналоговый сигнал')
plt.xlabel('Время t, с')
plt.ylabel('Амплитуда y(t)')
plt.grid()

plt.subplot(3, 1, 2)
plt.stem(t4, y4, basefmt=" ")
plt.plot(t_analog, y(t_analog), 'b--', alpha=0.3)
plt.title(f'Дискретизация, fs = {fs4} Гц (x4)')
plt.xlabel('Время t, с')
plt.ylabel('Амплитуда y[n]')
plt.grid()

plt.subplot(3, 1, 3)
plt.stem(freqs4[:half4], amp4, basefmt=" ")
plt.title('Спектр при fs x4')
plt.xlabel('Частота f, Гц')
plt.ylabel('Амплитуда')
plt.xlim(0, 60)
plt.grid()
plt.tight_layout()
plt.show()
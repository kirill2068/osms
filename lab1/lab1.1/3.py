import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import os
os.makedirs('images', exist_ok=True) 
# Вариант 19
A = 6
f = 15
phi = np.pi / 10

fs = 200
t = np.arange(0, 1, 1 / fs)
y_ideal = A * np.sin(2 * np.pi * f * t + phi)

def quantize(signal, bits):
    levels = 2 ** bits
    step = (2 * A) / levels
    return np.round(signal / step) * step

def get_spectrum(signal, fs):
    N = len(signal)
    Y = fft(signal)
    freqs = fftfreq(N, 1 / fs)[:N // 2]
    amp = np.abs(Y[:N // 2]) / N * 2
    return freqs, amp

# Создаем сетку 2 строки x 3 столбца
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten() # Делаем одномерный массив для удобного перебора

# --- 1. Идеальный сигнал (без АЦП) ---
f_ax, amp = get_spectrum(y_ideal, fs)
ax = axes[0]
ax.plot(f_ax, amp, color='green')
ax.set_title('Идеальный сигнал (без АЦП)')
ax.set_xlabel('Частота f, Гц')
ax.set_ylabel('Амплитуда')
ax.set_xlim(0, 100)
ax.grid()

# --- 2. Сигналы с разной разрядностью ---
bits_list = [2, 3, 4, 5, 6] # Добавили 2 бита для наглядности

for i, bits in enumerate(bits_list):
    y_q = quantize(y_ideal, bits)
    err = np.mean(np.abs(y_ideal - y_q))
    print(f"Разрядность: {bits} бит, средняя ошибка квантования: {err:.4f}")

    f_ax, amp = get_spectrum(y_q, fs)
    ax = axes[i + 1]
    ax.plot(f_ax, amp, color='red')
    ax.set_title(f'Спектр, АЦП {bits} бит')
    ax.set_xlabel('Частота f, Гц')
    ax.set_ylabel('Амплитуда')
    ax.set_xlim(0, 100)
    ax.grid()

plt.tight_layout()
plt.savefig('images/p13.png')
plt.show()
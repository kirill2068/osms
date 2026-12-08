import numpy as np
import sounddevice as sd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

fs = 44100
freqs = np.array([261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88])

keys = {"a": 0, "s": 1, "d": 2, "f": 3, "g": 4, "h": 5, "j": 6}

vol = np.zeros(7)   
cur = np.zeros(7)  
pos = 0             

def callback(outdata, frames, time, status):
    global cur, pos
    n = np.arange(pos, pos + frames) / fs               
    a = np.linspace(cur, vol, frames)                    
    wave = np.sin(2 * np.pi * np.outer(n, freqs)) * a    
    outdata[:, 0] = wave.sum(axis=1) * 0.14              # складываем все ноты
    cur = vol.copy()
    pos = pos + frames


def press(event):
    if event.key in keys:
        vol[keys[event.key]] = 1


def release(event):
    if event.key in keys:
        vol[keys[event.key]] = 0


for name in list(plt.rcParams):
    if name.startswith("keymap."):
        plt.rcParams[name] = []

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))
fig.canvas.mpl_connect("key_press_event", press)
fig.canvas.mpl_connect("key_release_event", release)

t = np.arange(8192) / fs
f = np.fft.rfftfreq(8192, 1 / fs)

# график 1: сигнал (882 отсчёта = 20 мс)
line1, = ax1.plot(t[:882] * 1000, np.zeros(882))
ax1.set_ylim(-7.5, 7.5)
ax1.set_xlabel("t, мс")
ax1.set_ylabel("y(t)")
ax1.grid()

# график 2: спектр (186 отсчётов = до 1000 Гц)
line2, = ax2.plot(f[:186], np.zeros(186))
ax2.set_xlim(0, 1000)
ax2.set_ylim(0, 1.1)
ax2.set_xlabel("f, Гц")
ax2.set_ylabel("амплитуда")
ax2.grid()

with sd.OutputStream(samplerate=fs, channels=1, blocksize=256, callback=callback):
    while plt.fignum_exists(fig.number):
        # сигнал = сумма синусоид нажатых нот
        s = (np.sin(2 * np.pi * np.outer(t, freqs)) * vol).sum(axis=1)
        line1.set_ydata(s[:882])
        line2.set_ydata(abs(np.fft.rfft(s * np.hanning(8192)))[:186] / 2048)
        plt.pause(0.03)
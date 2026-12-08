# Вариант 19: y(t) = 6*sin(2*pi*f*t + pi/10), f = 15
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('images', exist_ok=True)   

f = 15
y = lambda t: 6 * np.sin(2 * np.pi * f * t + np.pi / 10)


t_cont = np.linspace(0, 1, 2000)
plt.figure()
plt.plot(t_cont, y(t_cont))
plt.xlabel('t, с'); plt.ylabel('y(t)'); plt.grid()
plt.savefig('images/p01.png')                   


f_max = f
print('f_max =', f_max, 'Гц')

fs_min = 2 * f_max + 1
print('fs_min =', fs_min, 'Гц')


def run(fs, file_spec, file_time):
    N = fs
    t = np.arange(N) / fs
    x = y(t).astype(np.float32)

    # п.5 - прямое преобразование Фурье
    X = np.fft.fft(x) / N
    fr = np.fft.fftfreq(N, 1 / fs)
    A = np.abs(X)
    width = fr[A > 0.01 * A.max()]
    print(f'fs={fs}: линии спектра на {np.round(width, 2)} Гц, '
          f'ширина = {width.max() - width.min():.1f} Гц, память = {x.nbytes} байт')

    plt.figure()                                    
    plt.stem(np.fft.fftshift(fr), np.fft.fftshift(A))
    plt.xlabel('f, Гц'); plt.ylabel('|X(f)|'); plt.grid()
    plt.savefig(f'images/{file_spec}.png')

    # п.6 - восстановление: отсчеты линией
    plt.figure()                                        
    plt.plot(t_cont, y(t_cont), label='оригинал')
    plt.plot(t, x, 'o-', label=f'отсчеты, fs={fs} Гц')
    plt.xlabel('t, с'); plt.ylabel('y'); plt.legend(); plt.grid()
    plt.savefig(f'images/{file_time}.png')



run(fs_min, 'p05_fs31', 'p06_fs31')

run(4 * fs_min, 'p07_spectrum_fs124', 'p07_samples_fs124')
plt.show()
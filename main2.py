import numpy as np
import matplotlib.pyplot as plt

INF = 8

# ----------------------------
# Plotting
# ----------------------------
def plot(signal, title=None, y_range=(-1, 3), figsize=(8,3), x_label='n (Time Index)', y_label='x[n]', saveTo=None):
    plt.figure(figsize=figsize)
    plt.xticks(np.arange(-INF, INF + 1, 1))
    y_range = (y_range[0], max(np.max(signal), y_range[1]) + 1)
    plt.ylim(*y_range)
    plt.stem(np.arange(-INF, INF + 1, 1), signal)
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.grid(True)
    if saveTo is not None:
        plt.savefig(saveTo)
    # plt.show()

# ----------------------------
# Initialize signal
# ----------------------------
def init_signal():
    return np.zeros(2*INF + 1)

# ----------------------------
# 1. Time reversal
# ----------------------------
def time_reverse(x: np.ndarray) -> np.ndarray:
    return x[::-1]

# ----------------------------
# 2. Even-odd decomposition
# ----------------------------
def even_odd_decompose(x: np.ndarray):
    xr = time_reverse(x)
    xe = (x + xr)/2
    xo = (x - xr)/2
    return xe, xo

# ----------------------------
# 3. Right shift (zero-padded)
# ----------------------------
def time_shift_right(x: np.ndarray, t0: int) -> np.ndarray:
    y = np.zeros_like(x)
    if t0 < len(x):
        y[t0:] = x[:-t0]
    return y

# ----------------------------
# 4. Left shift (zero-padded)
# ----------------------------
def time_shift_left(x: np.ndarray, t0: int) -> np.ndarray:
    y = np.zeros_like(x)
    if t0 < len(x):
        y[:-t0] = x[t0:]
    return y

# ----------------------------
# 5. Integer scaling (compression / downsampling)
# ----------------------------
def time_scale_signal(x: np.ndarray, k: int) -> np.ndarray:
    y = np.zeros_like(x)
    center = len(x)//2
    indices = np.arange(-INF, INF+1, k) + center
    indices = indices[(indices >= 0) & (indices < len(x))]
    y[indices] = x[indices]
    return y

# ----------------------------
# 6. Fractional scaling with interpolation
# ----------------------------
def time_scale_signal_interpolate(x: np.ndarray, k: float) -> np.ndarray:
    n = np.arange(len(x))
    center = len(x)//2
    n_scaled = (n - center)/k + center
    y = np.interp(n, n_scaled, x, left=0, right=0)
    return y

# ----------------------------
# 7. Downsampling
# ----------------------------
def downsample_fixed(x: np.ndarray, M: int) -> np.ndarray:
    # Downsample but keep same length by zero-padding missing samples
    y = np.zeros_like(x)
    indices = np.arange(0, len(x), M)
    y[indices] = x[indices]
    return y

# ----------------------------
# 8. Upsampling (zero insertion, fixed length)
# ----------------------------
def upsample_fixed(x: np.ndarray, L: int) -> np.ndarray:
    n = np.arange(len(x))
    n_up = n / L
    y = np.interp(n, n_up, x, left=0, right=0)
    return y

# ----------------------------
# 9. Upsampling with averaging (linear interpolation, fixed length)
# ----------------------------
def upsample_avg_fixed(x: np.ndarray) -> np.ndarray:
    n = np.arange(len(x))
    n_scaled = np.linspace(0, len(x)-1, len(x)) / 2
    y = np.interp(n, n_scaled, x, left=0, right=0)
    return y

# ----------------------------
# 10. General linear upsampling (fixed length)
# ----------------------------
def upsample_linear_fixed(x: np.ndarray, L: int) -> np.ndarray:
    n = np.arange(len(x))
    n_scaled = np.linspace(0, len(x)-1, len(x)) / L
    y = np.interp(n, n_scaled, x, left=0, right=0)
    return y

# ----------------------------
# 11. Amplitude scaling
# ----------------------------
def amplitude_scale(x: np.ndarray, A: float) -> np.ndarray:
    return A * x

# ----------------------------
# 12. Signal addition
# ----------------------------
def signal_add(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return x1 + x2

# ----------------------------
# 13. Signal multiplication
# ----------------------------
def signal_multiply(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return x1 * x2

# ----------------------------
# Main
# ----------------------------
def main():
    signal = init_signal()
    # sample signal around center
    signal[INF] = 1
    signal[INF+1] = 0.5
    signal[INF-1] = 2
    signal[INF+2] = 1
    signal[INF-2] = 0.5

    # Original
    plot(signal, title='Original Signal(x[n])')

    # Reversal and even-odd
    plot(time_reverse(signal), title='Time Reversed x[-n]')
    xe, xo = even_odd_decompose(signal)
    plot(xe, title='Even Component xe[n]')
    plot(xo, title='Odd Component xo[n]')

    # Shifts
    plot(time_shift_right(signal, 2), title='Right Shift by 2')
    plot(time_shift_left(signal, 2), title='Left Shift by 2')

    # Scaling
    plot(time_scale_signal(signal, 2), title='Integer scaling x[n/2]')
    plot(time_scale_signal_interpolate(signal, 2), title='Fractional scaling x[n/2] with interpolation')

    # Downsample / Upsample
    plot(downsample_fixed(signal,2), title='Downsample by 2 (fixed length)')
    plot(upsample_fixed(signal,2), title='Upsample by 2 (zeros, fixed length)')
    plot(upsample_avg_fixed(signal), title='Upsample by 2 (average, fixed length)')
    plot(upsample_linear_fixed(signal,3), title='Upsample by 3 (linear, fixed length)')

    # Amplitude / addition / multiplication
    plot(amplitude_scale(signal,2), title='Amplitude scaled x[n]*2')
    plot(signal_add(signal, signal), title='x[n]+x[n]')
    plot(signal_multiply(signal, signal), title='x[n]*x[n]')

    plt.show()

if __name__ == "__main__":
    main()

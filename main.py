import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Parameters
# ----------------------------
T_MIN, T_MAX, N = -4.0, 4.0, 4001

# ----------------------------
# Base signal
# ----------------------------
def x_of_t(t: np.ndarray) -> np.ndarray:
    """
    Base signal x(t)
    """
    tri0 = np.zeros_like(t)
    m0 = np.abs(t) <= 1
    tri0[m0] = 1 - np.abs(t[m0])

    ramp = np.zeros_like(t)
    m1 = np.abs(t) <= 1
    ramp[m1] = t[m1]

    tri_shift = np.zeros_like(t)
    u = t - 1.2
    m2 = np.abs(u) <= 1
    tri_shift[m2] = 1 - np.abs(u[m2])

    return tri0 + 0.6*ramp + 0.4*tri_shift

# ----------------------------
# Discrete-time operations
# ----------------------------

# 1. Time reversal
def time_reverse(x: np.ndarray) -> np.ndarray:
    return x[::-1]

# 2. Even-odd decomposition
def even_odd_decompose(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xr = time_reverse(x)
    xe = (x + xr)/2
    xo = (x - xr)/2
    return xe, xo

# 3. Right shift (zero-padded)
def time_shift_right(x: np.ndarray, t: np.ndarray, t0: float) -> np.ndarray:
    dt = t[1] - t[0]
    k = int(round(t0/dt))
    y = np.zeros_like(x)
    if k < len(x):
        y[k:] = x[:-k]
    return y

# 4. Left shift (zero-padded)
def time_shift_left(x: np.ndarray, t: np.ndarray, t0: float) -> np.ndarray:
    dt = t[1] - t[0]
    k = int(round(t0/dt))
    y = np.zeros_like(x)
    if k < len(x):
        y[:-k] = x[k:]
    return y

# 5. Time scaling (CTS-style, interpolation)
def time_scale(x: np.ndarray, t: np.ndarray, a: float) -> np.ndarray:
    t_scaled = t / a
    return np.interp(t_scaled, t, x, left=0, right=0)

# 6. Downsample (DTS)
def downsample(x: np.ndarray, M: int) -> np.ndarray:
    return x[::M]

# 7. Upsample (zero insertion, DTS)
def upsample(x: np.ndarray, L: int) -> np.ndarray:
    y = np.zeros(len(x)*L)
    y[::L] = x
    return y

# 8. Upsample with averaging (linear interpolation, L=2)
def upsample_avg(x: np.ndarray) -> np.ndarray:
    y = np.zeros(2*len(x))
    for n in range(len(x)-1):
        y[2*n] = x[n]
        y[2*n+1] = 0.5*(x[n] + x[n+1])
    y[-2:] = x[-1]
    return y

# 9. General upsample linear (any L)
def upsample_linear(x: np.ndarray, L: int) -> np.ndarray:
    y = np.zeros(len(x)*L)
    for n in range(len(x)-1):
        for k in range(L):
            y[n*L + k] = (1 - k/L)*x[n] + (k/L)*x[n+1]
    y[-L:] = x[-1]
    return y

# 10. Amplitude scaling
def amplitude_scale(x: np.ndarray, A: float) -> np.ndarray:
    return A * x

# 11. Signal addition
def signal_add(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return x1 + x2

# 12. Signal multiplication
def signal_multiply(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return x1 * x2

# ----------------------------
# Plotting helpers
# ----------------------------
def plot_pair(t: np.ndarray, x: np.ndarray, xr: np.ndarray, title="Time Reversal"):
    plt.figure()
    plt.plot(t, x, label='x(t)')
    plt.plot(t, xr, label='x(-t)')
    plt.title(title)
    plt.xlabel('t')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()

def plot_three(t: np.ndarray, x: np.ndarray, xe: np.ndarray, xo: np.ndarray, title="Even–Odd Decomposition"):
    plt.figure()
    plt.plot(t, x, label='x(t)')
    plt.plot(t, xe, label='xe(t)')
    plt.plot(t, xo, label='xo(t)')
    plt.title(title)
    plt.xlabel('t')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()

# ----------------------------
# Main
# ----------------------------
def main():
    t = np.linspace(T_MIN, T_MAX, N)
    x = x_of_t(t)

    # 1. Time reverse / even-odd
    xr = time_reverse(x)
    xe, xo = even_odd_decompose(x)

    # 2. Shifts
    x_right = time_shift_right(x, t, 1.0)
    x_left = time_shift_left(x, t, 1.0)

    # 3. Scaling
    x_scaled = time_scale(x, t, 0.5)

    # 4. Upsample / downsample
    x_down = downsample(x, 2)
    x_up = upsample(x, 2)
    x_up_avg = upsample_avg(x)
    x_up_lin = upsample_linear(x, 3)

    # 5. Plot examples
    plot_pair(t, x, xr)
    plot_three(t, x, xe, xo)

    plt.figure()
    plt.plot(t, x, label='Original')
    plt.plot(t, x_right, label='Right Shift')
    plt.plot(t, x_left, label='Left Shift')
    plt.plot(t, x_scaled, label='Scaled')
    plt.title("Shift & Scale")
    plt.legend()
    plt.grid(True)

    plt.show()

if __name__ == "__main__":
    main()

import numpy as np


def time_shift(x: np.ndarray, t: np.ndarray, t0: float) -> np.ndarray:
    """
    Time shift by t0 (positive t0 shifts right).
    """
    dt = t[1] - t[0]
    k = int(round(t0/dt))
    return np.roll(x,k)


def downsample(x: np.ndarray, M: int) -> np.ndarray:
    """
    Downsample by factor M.
    """
    return x[::M]

def upsample(x: np.ndarray, L: int) -> np.ndarray:
    """
    Upsample by factor L (zero insertion).
    """

    y = np.zeros(len(x) * L)
    y[::L] = x
    return y


def time_scale(x: np.ndarray, t: np.ndarray, a: float) -> np.ndarray:
    """
    Time scaling: a > 1 compresses, 0 < a < 1 expands.
    """
    t_scaled = t/a
    np.interp(t_scaled,t,x,left = 0,right = 0)



def upsample_custom(x: np.ndarray, L: int) -> np.ndarray:
    """
    Upsample by factor L (zero insertion).
    """
    y = np.zeros(L * len(x))
    y[::L] = x
    
    for i in range(1,len(y)-1,L):
        y[i] = 0.5 * (y[i-1] + y[i+1])

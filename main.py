import numpy as np
import math
import matplotlib.pyplot as plt
from pathlib import Path

def integrate_trap(func, a, b, num=20001):
    x = np.linspace(a, b, num)
    y = func(x)
    return np.trapezoid(y, x)

def f_even_n(x, n):
    return (x**n) * np.exp(-(x**2) / n)

def fourier_coefficients(f, a_interval, b_interval, N, num_integ=20001):
    L = b_interval - a_interval
    factor = 2.0 / L
    a0 = factor * integrate_trap(lambda x: f(x), a_interval, b_interval, num=num_integ)
    a_coef = np.zeros(N+1)
    b_coef = np.zeros(N+1)
    a_coef[0] = a0
    for k in range(1, N+1):
        omega_x = lambda x: (2.0 * np.pi * (x - a_interval) / L) * k
        ak = factor * integrate_trap(lambda x: f(x) * np.cos(omega_x(x)), a_interval, b_interval, num=num_integ)
        bk = factor * integrate_trap(lambda x: f(x) * np.sin(omega_x(x)), a_interval, b_interval, num=num_integ)
        a_coef[k] = ak
        b_coef[k] = bk
    return a_coef, b_coef

def fourier_partial_sum(a_coef, b_coef, a_interval, b_interval, x_points):
    L = b_interval - a_interval
    a0 = a_coef[0]
    S = np.full_like(x_points, a0/2.0, dtype=float)
    for k in range(1, len(a_coef)):
        omega = 2.0 * np.pi * k / L
        arg = omega * (x_points - a_interval)
        S += a_coef[k] * np.cos(arg) + b_coef[k] * np.sin(arg)
    return S

def fourier_partial_sum_at_x(a_coef, b_coef, a_interval, b_interval, x):
    L = b_interval - a_interval
    a0 = a_coef[0]
    S = a0 / 2.0
    for k in range(1, len(a_coef)):
        omega = 2.0 * np.pi * k / L
        arg = omega * (x - a_interval)
        S += a_coef[k] * np.cos(arg) + b_coef[k] * np.sin(arg)
    return S

def harmonic_functions(a_coef, b_coef, a_interval, b_interval, x_points, N):
    """Return a list of arrays, one for each harmonic k = 0..N."""
    L = b_interval - a_interval
    harmonics = []
    for k in range(N+1):
        if k == 0:
            harmonic = np.full_like(x_points, a_coef[0]/2.0)
        else:
            omega = 2.0 * np.pi * k / L
            arg = omega * (x_points - a_interval)
            harmonic = a_coef[k] * np.cos(arg) + b_coef[k] * np.sin(arg)
        harmonics.append(harmonic)
    return harmonics

def main():
    # Parameters
    n = 4
    a_interval, b_interval = -math.pi, math.pi
    N = 10  

    # User input for x
    print(f"Enter a value for x in [{a_interval}, {b_interval}] (e.g., 0 or 1):")
    try:
        x = float(input().strip())
    except Exception:
        print("Invalid input. Please enter a number.")
        return
    if x < a_interval or x > b_interval:
        print(f"x is out of interval [{a_interval}, {b_interval}]")
        return

    # Calculate coefficients
    print("Computing Fourier coefficients...")
    a_coef, b_coef = fourier_coefficients(lambda x: f_even_n(x, n), a_interval, b_interval, N, num_integ=20001)

    # Compute f(x) and S_N(x) at the given x
    fx = f_even_n(x, n)
    S_Nx = fourier_partial_sum_at_x(a_coef, b_coef, a_interval, b_interval, x)

    print(f"\nAt x = {x: .5f}:")
    print(f"  f(x)     = {fx: .8f}")
    print(f"  S_N(x)   = {S_Nx: .8f}")
    print(f"  Error    = {abs(fx - S_Nx): .8e}")

    outdir = Path("fourier_results")
    outdir.mkdir(exist_ok=True)

    # Plot spectrum of coefficients
    plt.figure(figsize=(10,5))
    plt.stem(np.arange(len(a_coef)), a_coef, linefmt='b-', markerfmt='bo', basefmt='k-', label='a_k')
    plt.stem(np.arange(len(b_coef)), b_coef, linefmt='r--', markerfmt='ro', basefmt='k-', label='b_k')
    plt.title('Spectrum of Fourier Coefficients')
    plt.xlabel('k')
    plt.ylabel('Coefficient Value')
    plt.legend()
    plt.grid(True)
    spectrum_img_path = outdir / f"even_variant_n{n}_N{N}_spectrum.png"
    plt.savefig(spectrum_img_path, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"Spectrum of coefficients saved as: {spectrum_img_path}")

    # Plot f(x) and S_N(x) on the same graph
    x_dense = np.linspace(a_interval, b_interval, 2001)
    fx_dense = f_even_n(x_dense, n)
    S_N_dense = fourier_partial_sum(a_coef, b_coef, a_interval, b_interval, x_dense)

    plt.figure(figsize=(10,4))
    plt.plot(x_dense, fx_dense, label='f(x)')
    plt.plot(x_dense, S_N_dense, label=f'Fourier S_{N}(x)')
    plt.scatter([x], [fx], color='blue', zorder=5, marker='o', label=f'f({x:.3f})')
    plt.scatter([x], [S_Nx], color='orange', zorder=5, marker='x', label=f'S_N({x:.3f})')
    plt.title(f'Function and Fourier Partial Sum (N={N})')
    plt.legend()
    plt.grid(True)
    func_img_path = outdir / f"even_variant_n{n}_N{N}_function_and_fourier.png"
    plt.savefig(func_img_path, bbox_inches='tight')
    plt.show()
    plt.close()
    print(f"Function and Fourier sum plot saved as: {func_img_path}")

    # Plot all harmonics k = 0..N separately
    # harmonics = harmonic_functions(a_coef, b_coef, a_interval, b_interval, x_dense, N)
    # plt.figure(figsize=(10,7))
    # for k, harm in enumerate(harmonics):
    #     plt.plot(x_dense, harm, label=f'Harmonic k={k}')
    # plt.title(f'Harmonic Functions (N={N})')
    # plt.xlabel('x')
    # plt.ylabel('Harmonic Value')
    # plt.legend()
    # plt.grid(True)
    # harmonics_img_path = outdir / f"even_variant_n{n}_N{N}_harmonics.png"
    # plt.savefig(harmonics_img_path, bbox_inches='tight')
    # plt.show()
    # plt.close()
    # print(f"Harmonics plot saved as: {harmonics_img_path}")

if __name__ == "__main__":
    main()
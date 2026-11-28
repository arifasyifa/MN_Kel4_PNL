import math
import mpmath as mp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.optimize import brentq

P, A, n, TOL = 18732500.0, 1077119.0, 24, 1e-10


def f(r):
    return (P * r) / (1.0 - (1.0 + r) ** (-n)) - A


def fp(r):
    q = 1.0 - (1.0 + r) ** (-n)
    return P * (q - n * r * (1.0 + r) ** (-n - 1.0)) / q**2


def newton_raphson(r0=0.0158, tol=TOL, maks=100):
    if r0 <= 0:
        raise ValueError("r0 harus > 0 (pada r = 0 penyebut f(r) bernilai nol)")
    r, jejak = r0, []
    for i in range(1, maks + 1):
        rn = r - f(r) / fp(r)
        jejak.append((i, r, f(r), fp(r), rn, abs(rn - r)))
        if abs(rn - r) < tol:
            return rn, i, jejak
        r = rn
    raise RuntimeError("Newton-Raphson tidak konvergen")


def regula_falsi(a=0.001, b=0.05, tol=TOL, maks=500):
    if f(a) * f(b) >= 0:
        raise ValueError("Interval tidak mengurung akar: f(a)*f(b) harus < 0")
    c_lama, jejak = None, []
    for i in range(1, maks + 1):
        fa, fb = f(a), f(b)
        c = (a * fb - b * fa) / (fb - fa)
        sel = None if c_lama is None else abs(c - c_lama)
        jejak.append((i, a, b, c, f(c), sel))
        if sel is not None and sel < tol:
            return c, i, jejak
        a, b = (a, c) if fa * f(c) < 0 else (c, b)
        c_lama = c
    raise RuntimeError("Regula Falsi tidak konvergen")


def biseksi(a=0.001, b=0.05, tol=TOL, maks=200):
    if f(a) * f(b) >= 0:
        raise ValueError("Interval tidak mengurung akar: f(a)*f(b) harus < 0")
    c_lama, jejak = None, []
    for i in range(1, maks + 1):
        c = 0.5 * (a + b)
        sel = None if c_lama is None else abs(c - c_lama)
        jejak.append((i, a, b, c, f(c), sel))
        if sel is not None and sel < tol:
            return c, i, jejak
        a, b = (a, c) if f(a) * f(c) < 0 else (c, b)
        c_lama = c
    raise RuntimeError("Biseksi tidak konvergen")


mp.mp.dps = 50
r_ref = mp.findroot(
    lambda x: mp.mpf("18732500") * x / (1 - (1 + x) ** (-24)) - mp.mpf("1077119"),
    mp.mpf("0.0275"),
)
r_brentq = brentq(f, 0.001, 0.05, xtol=1e-15)
try:
    import numpy_financial as npf

    r_rate = float(npf.rate(n, -A, P, 0))
except ImportError:
    r_rate = None

hasil = {
    "Newton-Raphson": newton_raphson(),
    "Regula Falsi": regula_falsi(),
    "Biseksi": biseksi(),
}
print(f"Solusi acuan (50 digit): {mp.nstr(r_ref, 20)}")
print(f"brentq (SciPy)         : {r_brentq:.15f}")
if r_rate is not None:
    print(f"rate (numpy-financial) : {r_rate:.15f}")
for nama, (r, it, _) in hasil.items():
    gal = abs(r - float(r_ref))
    print(
        f"{nama:15s}: r = {r:.14f}  iterasi = {it:2d}  galat abs = {gal:.2e}"
        f"  galat rel = {gal / float(r_ref):.2e}  |f(r)| = {abs(f(r)):.2e}"
    )

print("\nTabel 4.1 Newton-Raphson: i, r_i, f(r_i), f'(r_i), r_i+1, |selisih|")
for i, ri, fi, dfi, rn, sel in hasil["Newton-Raphson"][2]:
    print(f"{i} {ri:.12f} {fi:15.6f} {dfi:14.2f} {rn:.12f} {sel:.4e}")
for nama, kunci, tabel in (
    ("Tabel 4.2 Regula Falsi", "Regula Falsi", None),
    ("Tabel 4.3 Biseksi", "Biseksi", (1, 2, 3, 5, 10, 15, 20, 25, 28, 29)),
):
    print(f"\n{nama}: i, a, b, c, f(c), |c_i - c_(i-1)|")
    for i, a_, b_, c_, fc, sel in hasil[kunci][2]:
        if tabel is None or i in tabel:
            print(
                f"{i:2d} {a_:.10f} {b_:.10f} {c_:.10f} {fc:14.4f} "
                f"{'--' if sel is None else format(sel, '.4e')}"
            )

r_nr_jejak = [0.0158] + [j[4] for j in hasil["Newton-Raphson"][2]]
e = [abs(mp.mpf(x) - r_ref) for x in r_nr_jejak]
print("Rasio e(i+1)/e(i)^2 :", [mp.nstr(e[i + 1] / e[i] ** 2, 4) for i in range(3)])
h = 1e-5
f2 = (f(float(r_ref) + h) - 2 * f(float(r_ref)) + f(float(r_ref) - h)) / h**2
print("Konstanta teoretis  :", f2 / (2 * fp(float(r_ref))))

print("\nToleransi | NR | RF | Bi")
for t in (1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
    print(
        f"{t:8.0e}  | {newton_raphson(tol=t)[1]:2d} | "
        f"{regula_falsi(tol=t)[1]:2d} | {biseksi(tol=t)[1]:2d}"
    )

print("\nKestabilan Newton-Raphson")
for r0 in (1e-4, 0.005, 0.0158, 0.05, 0.1, 0.5, 2.0):
    r, it, _ = newton_raphson(r0)
    print(f"r0 = {r0:<7} -> {r * 100:.8f}%  iterasi = {it}")
print("Kestabilan interval")
for a, b in ((0.01, 0.04), (0.001, 0.05), (0.0001, 0.10)):
    print(f"[{a}, {b}] RF = {regula_falsi(a, b)[1]}  Biseksi = {biseksi(a, b)[1]}")

print("\nSensitivitas angsuran")
for A_alt in (1077118, 1077120):
    r_alt = mp.findroot(
        lambda x: mp.mpf("18732500") * x / (1 - (1 + x) ** (-24)) - mp.mpf(A_alt),
        mp.mpf("0.0275"),
    )
    print(f"A = {A_alt}: selisih r = {mp.nstr(r_alt - r_ref, 4)}")

r = float(r_ref)
print(
    f"\nr* = {r * 100:.7f}%/bln | nominal = {12 * r * 100:.2f}% | "
    f"EAR = {((1 + r) ** 12 - 1) * 100:.2f}%"
    f" | r*/flat = {r / (0.19 / 12):.2f}"
)
sisa, total_bunga, jadwal = P, 0.0, []
for k in range(1, n + 1):
    bunga = r * sisa
    pokok = A - bunga
    sisa -= pokok
    total_bunga += bunga
    jadwal.append((k, A, bunga, pokok, sisa))
for k, a_, b_, p_, s_ in jadwal:
    if k in (1, 2, 6, 12, 18, 23, 24):
        print(
            f"bulan {k:2d}: bunga {b_:12,.0f} pokok {p_:12,.0f} sisa {abs(s_):13,.0f}"
        )
print(f"Total bunga efektif = {total_bunga:,.0f}  (cek: n*A - P = {n * A - P:,.0f})")
print(f"Bunga flat per bulan = {P * 0.19 / 12:,.0f}")

DPI_LAYAR, DPI_SIMPAN = 100, 200
UKURAN = (9.6, 5.4)

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
ribuan = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
BIRU, MERAH, HIJAU = "#1B4F72", "#C0392B", "#1E8449"


def buat_gambar(ukuran=UKURAN):
    fig, ax = plt.subplots(figsize=ukuran, dpi=DPI_LAYAR)
    return fig, ax


def simpan(fig, nama):
    fig.tight_layout()
    fig.savefig(nama, dpi=DPI_SIMPAN)


rs = np.linspace(0.001, 0.05, 400)
fig1, ax = buat_gambar()
ax.plot(
    rs * 100,
    [f(x) for x in rs],
    color=BIRU,
    lw=3,
    label=r"$f(r)=\frac{P\cdot r}{1-(1+r)^{-n}}-A$",
)
ax.axhline(0, color="#555", ls="--", lw=1.2)
ax.scatter(
    [float(r_ref) * 100],
    [0],
    color=MERAH,
    s=120,
    zorder=5,
    label=r"Akar $r^*\approx 2{,}7550\%$",
)
ax.annotate(
    r"Akar $r^*=2{,}7550\%$ / bulan ($f(r^*)=0$)",
    xy=(2.755, 0),
    xytext=(3.3, -110000),
    color=MERAH,
    arrowprops=dict(arrowstyle="->", color=MERAH),
    fontsize=13,
)
ax.set_xlabel("Suku Bunga Efektif Bulanan $r$ (%)", fontsize=14)
ax.set_ylabel("$f(r)$ \u2014 Selisih Angsuran (Rp)", fontsize=14)
ax.yaxis.set_major_formatter(ribuan)
ax.set_title(
    "Kurva Fungsi Nonlinear $f(r)$ pada Interval [0,1%; 5,0%]",
    fontsize=15,
    fontweight="bold",
)
ax.grid(ls=":", alpha=0.6)
ax.legend(loc="upper left", fontsize=12)
simpan(fig1, "gambar_4_1.png")

fig2, ax = buat_gambar()
nr = [(j[0], j[5]) for j in hasil["Newton-Raphson"][2]]
rf = [(j[0], j[5]) for j in hasil["Regula Falsi"][2] if j[5]]
bi = [(j[0], j[5]) for j in hasil["Biseksi"][2] if j[5]]
for dat, w, m, c in (
    (nr, "Newton-Raphson", "o", MERAH),
    (rf, "Regula Falsi", "s", HIJAU),
    (bi, "Biseksi", "^", BIRU),
):
    ax.semilogy(
        *zip(*dat), marker=m, color=c, lw=2.5, label=f"{w} ({hasil[w][1]} iterasi)"
    )
ax.axhline(TOL, color="#666", ls="--", label=r"Toleransi $\varepsilon=10^{-10}$")
ax.set_xlabel("Iterasi ke-$i$", fontsize=13)
ax.set_ylabel(r"Galat Hampiran $|r_i-r_{i-1}|$", fontsize=13)
ax.set_title(
    "Perbandingan Laju Konvergensi Tiga Metode (Skala Logaritmik)",
    fontsize=15,
    fontweight="bold",
)
ax.grid(ls=":", alpha=0.6)
ax.legend(fontsize=11)
simpan(fig2, "gambar_4_2.png")

fig3, ax = buat_gambar((9.6, 5.26))
ks = [j[0] for j in jadwal]
pokok_rb = np.array([j[3] for j in jadwal]) / 1000
bunga_rb = np.array([j[2] for j in jadwal]) / 1000
ax.bar(ks, pokok_rb, color=BIRU, label="Porsi Pokok Pinjaman")
ax.bar(
    ks,
    bunga_rb,
    bottom=pokok_rb,
    color="#D98880",
    label="Porsi Bunga Efektif ($r^*=2{,}755\\%$)",
)
ax.axhline(
    P * 0.19 / 12 / 1000,
    color="#7D3C98",
    ls="--",
    lw=1.5,
    label="Bunga Flat Bulanan (Rp296,60 ribu)",
)
ax.set_xticks(range(1, 25, 2))
ax.set_ylim(0, 1400)
ax.set_xlabel("Bulan ke-$k$", fontsize=13)
ax.set_ylabel("Nominal (Ribu Rupiah)", fontsize=13)
ax.set_title(
    "Komposisi Angsuran Bulanan pada Jadwal Amortisasi ($r^*=2{,}7550\\%$)",
    fontsize=14,
    fontweight="bold",
)
ax.grid(axis="y", ls=":", alpha=0.6)
ax.legend(loc="upper center", ncol=3, fontsize=10)
simpan(fig3, "gambar_4_3.png")

plt.show()
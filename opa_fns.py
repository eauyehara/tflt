import matplotlib.pyplot as plt
import numpy as np
import tidy3d as td
from scipy.interpolate import UnivariateSpline, interp1d
from scipy.signal import find_peaks

import os
# import glob
import h5py
from datetime import datetime
from numpy import ndarray

from pint import UnitRegistry
u = UnitRegistry()

def get_poynting(mode_data, mode_index=0, propagation_axis="y"):
    """
    Calculate Poynting vector (S=1/2*(E x H^*) \cdot \hat{z}) for specified mode_index from tidy3d mode_data.  
    If mode_data is a function of frequency, outputs S, where S is an array of frequencies.
    If normalize=True, normalizes S at each frequency so that S(fn) peak value is one.
    """
    # Extract fields for the desired mode
    Ex = mode_data.Ex.sel(mode_index=mode_index)
    Ey = mode_data.Ey.sel(mode_index=mode_index)
    Ez = mode_data.Ez.sel(mode_index=mode_index)
    Hx = mode_data.Hx.sel(mode_index=mode_index)
    Hy = mode_data.Hy.sel(mode_index=mode_index)
    Hz = mode_data.Hz.sel(mode_index=mode_index)

    # Discretization grid of the mode monitor
    grid = mode_data.grid_expanded

    # Interpolate fields before multiplying (colocate)
    Ex_g = Ex.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    Ey_g = Ey.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    Ez_g = Ez.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    Hx_g = Hx.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    Hy_g = Hy.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    Hz_g = Hz.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})

    # Calculate S components
    if propagation_axis == 'y':
        S = 0.5 * (Ez_g * Hx_g.conj() - Ex_g * Hz_g.conj()).real 
    elif propagation_axis == 'x':
        S = 0.5 * (Ey_g * Hz_g.conj() - Ez_g * Hy_g.conj()).real 
    elif propagation_axis == 'z':
        S = 0.5 * (Ex_g * Hy_g.conj() - Ey_g * Hx_g.conj()).real 

    return S


def get_E(mode_data, mode_index=0, colocate=True):
    # Extract fields for the desired mode
    Ex = mode_data.Ex.sel(mode_index=mode_index)
    Ey = mode_data.Ey.sel(mode_index=mode_index)
    Ez = mode_data.Ez.sel(mode_index=mode_index)

    # Discretization grid of the mode monitor
    grid = mode_data.grid_expanded

    # Discretization grid of the mode monitor
    if colocate:
        grid = mode_data.grid_expanded
        # Interpolate fields before multiplying (colocate)
        Ex_g = Ex.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
        Ey_g = Ey.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
        Ez_g = Ez.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    else:
        Ex_g = Ex
        Ey_g = Ey
        Ez_g = Ez

    return Ex_g, Ey_g, Ez_g


def get_H(mode_data, mode_index=0, colocate=True):
    # Extract fields for the desired mode
    Hx = mode_data.Hx.sel(mode_index=mode_index)
    Hy = mode_data.Hy.sel(mode_index=mode_index)
    Hz = mode_data.Hz.sel(mode_index=mode_index)

    # Discretization grid of the mode monitor
    grid = mode_data.grid_expanded

    # Discretization grid of the mode monitor
    if colocate:
        grid = mode_data.grid_expanded
        # Interpolate fields before multiplying (colocate)
        Hx_g = Hx.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
        Hy_g = Hy.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
        Hz_g = Hz.interp(x=grid.boundaries.x, z=grid.boundaries.z, kwargs={"fill_value": "extrapolate"})
    else:
        Hx_g = Hx
        Hy_g = Hy
        Hz_g = Hz

    return Hx_g, Hy_g, Hz_g


def thz_to_nm(f_thz):
    # Strip units
    return (1*u.c).to(u.m/u.s).m / (f_thz * 1e12) * 1e9


def nm_to_thz(λ):
    # Strip units
    return (1*u.c).to(u.m/u.s).m / (λ * 1e-9) * 1e-12


def calc_Aeff(mode_data, fs, fi, fp, mode_index=0, verbose=False):
    """
    Calculate A_eff for OPA 
    """
    Z0 = np.sqrt(1* u.magnetic_constant /(1* u.electric_constant)).to(u.ohm) #impedance of free space

    f = mode_data.n_eff.f.values
    n_eff = interp1d(f, mode_data.n_eff.sel(mode_index=mode_index).values, kind="cubic")

    Nbar_s = np.sqrt(2*Z0.m / n_eff(fs.m))
    Nbar_p = np.sqrt(2*Z0.m / n_eff(fp.m))
    Nbar_i = np.sqrt(2*Z0.m / n_eff(fi.m))

    Ex, _, _ = get_E(mode_data, mode_index=mode_index, colocate=True)

    overlap_int = (Ex.interp(f=fp.to(u.Hz).m, method="cubic") * Ex.interp(f=fs.to(u.Hz).m, method="cubic").conj() * Ex.interp(f=fi.to(u.Hz).m, method="cubic").conj()).integrate(coord=['x', 'z']).values[0]
    A_eff = (Nbar_s * Nbar_p * Nbar_i / np.abs(overlap_int))**2 * u.um**2

    if verbose:
        print(f"A_eff: {A_eff :2.3f}") 

    return A_eff


def calc_κj(mode_data, fp, fs, fi, deff, mode_index=0):
    """
    Calculate nonlinear coefficients κj. 
    Returns κp, κs, κi
    """
    A_eff = calc_Aeff(mode_data, fs, fi, fp, mode_index=0)

    f = mode_data.n_eff.f.values
    n_eff = interp1d(f, mode_data.n_eff.sel(mode_index=mode_index).values, kind="cubic")

    ωp = 2*np.pi * fp
    ωs = 2*np.pi * fs
    ωi = 2*np.pi * fi

    Z0 = np.sqrt(1* u.magnetic_constant /(1* u.electric_constant)).to(u.ohm) #impedance of free space
    const = (np.sqrt(2 * Z0) * deff / (u.c * np.sqrt(n_eff(fp) * n_eff(fs) * n_eff(fi) * A_eff))).to(u.s/(u.W**0.5 * u.m))
    κs = (const * ωs).to(np.sqrt(1/(u.W*u.cm**2)))
    κi = (const * ωi).to(np.sqrt(1/(u.W*u.cm**2)))
    κp = (const * ωp).to(np.sqrt(1/(u.W*u.cm**2)))

    return κp, κs, κi


def approx_opa_gain(κs, κi, Δβ, L, Pp, verbose=False):
    """
    Calculate opa gain (no loss, undepleted pump approximation)
    Pp: input pump power
    """
    γ = np.sqrt(κs * κi * Pp + 0j).to(1/u.cm)
    g = np.sqrt(γ**2 - (Δβ/2)**2 + 0j).to(1/u.cm)
    G = (1 + np.abs((γ/g))**2 * np.abs(np.sinh(g*L))**2).to(u.dimensionless)

    #print phase mismatch factor
    rho = np.abs(Δβ / (2*γ)).to(u.dimensionless)

    if verbose:
        print(f"Phase mismatch factor: {rho :2.3f}")

    return G, g
    

def calc_Aeff_shg(mode_data, fp, mode_index=0, verbose=False):
    """
    Calculate A_eff for shg 
    """
    fshg = fp * 2
    Z0 = np.sqrt(1* u.magnetic_constant /(1* u.electric_constant)).to(u.ohm) #impedance of free space

    f = mode_data.n_eff.f.values
    n_eff = interp1d(f, mode_data.n_eff.sel(mode_index=mode_index).values, kind="cubic")

    Nbar_shg = np.sqrt(2*Z0.m / n_eff(fshg.m))
    Nbar_p = np.sqrt(2*Z0.m / n_eff(fp.m))

    Ex, _, _ = get_E(mode_data, mode_index=mode_index, colocate=True)

    overlap_int = (Ex.interp(f=fp.to(u.Hz).m, method="cubic")**2 * Ex.interp(f=fshg.to(u.Hz).m, method="cubic").conj()).integrate(coord=['x', 'z']).values[0]
    A_eff = (Nbar_shg * Nbar_p**2 / np.abs(overlap_int))**2 * u.um**2

    if verbose:
        print(f"A_eff: {A_eff :2.3f}") 

    return A_eff


def calc_κshg(mode_data, fp, deff, mode_index=0):
    """
    Calculate nonlinear coefficients  
    Returns κp
    """
    A_eff = calc_Aeff_shg(mode_data, fp, mode_index=0)
    fshg = fp * 2

    f = mode_data.n_eff.f.values
    n_eff = interp1d(f, mode_data.n_eff.sel(mode_index=mode_index).values, kind="cubic")

    ωp = 2*np.pi * fp
    # ωshg = 2*np.pi * fshg

    Z0 = np.sqrt(1* u.magnetic_constant /(1* u.electric_constant)).to(u.ohm) #impedance of free space
    const = (np.sqrt(2 * Z0) * deff / (u.c * np.sqrt(n_eff(fp)**2 * n_eff(fshg) * A_eff))).to(u.s/(u.W**0.5 * u.m))
    κ = (const * ωp).to(np.sqrt(1/(u.W*u.cm**2)))

    return κ


def approx_shg_efficiency(κ, L, Δβ, Pp, verbose=True):
    """
    Assumes lossless, undepleted pump
    Returns conversion efficiency (η), Pshg, phase-matched conversion efficiency (η0)
    """
    η0 = (κ**2).to(1/(u.W*u.cm**2))  #phase-matched shg conversion efficiency
    η = (η0 * Pp * (np.sinc((Δβ * L / 2).to(u.dimensionless).m))**2 * L**2).to(u.dimensionless)
    Pshg = (η * Pp).to(u.W)
    if verbose:
        print(f"η0 = {η0:2.3f}")

    return η, Pshg, η0

#%% Processing OPA gain bands

def _band(x, G, pk, level, lo=0, hi=None):
    """
    Contiguous region around index pk where G >= level, searched within [lo, hi].
    Returns (jL, jR, xL, xR): index limits and interpolated x at the level crossings.
    xL / xR are NaN if the band reaches the search boundary.
    """
    hi = len(G) - 1 if hi is None else hi
    below_L = np.flatnonzero(G[lo:pk + 1] < level)
    below_R = np.flatnonzero(G[pk:hi + 1] < level)
    if below_L.size:
        j = lo + below_L[-1]                              # G[j] < level <= G[j+1]
        jL, xL = j + 1, np.interp(level, [G[j], G[j + 1]], [x[j], x[j + 1]])
    else:
        jL, xL = lo, np.nan
    if below_R.size:
        j = pk + below_R[0]                               # G[j-1] >= level > G[j]
        jR, xR = j - 1, np.interp(level, [G[j], G[j - 1]], [x[j], x[j - 1]])
    else:
        jR, xR = hi, np.nan
    return jL, jR, xL, xR


def get_gain_bands(G_2d, f_2d, V_arr, G_thresh=1, max_band_diff=6.0, merged_center="dip",
                   wavenumber=False, N_interp=5000, verbose=False, return_df=False, xlim_λ=(900, 2500)):
    """
    Signal/idler gain-band centers and 3-dB bandwidths, computed on a uniform frequency grid.

    G_2d          : linear gain, shape (len(V_arr), Nf)
    f_2d          : frequencies in THz (array or pint Quantity), same shape as G_2d
    G_thresh      : minimum peak height (dB)
    max_band_diff : a peak outside the main band only counts as a second band if it is
                    within this many dB of the main peak (rejects sinc sidelobes)
    merged_center : "dip" -> minimum between the shoulder peaks of a merged band
                    "mid" -> frequency midpoint of the band's 3-dB edges
    wavenumber    : if True, bandwidths are returned in cm^-1 (Δν̃ = Δf/c) and verbose
                    plots use a cm^-1 x-axis. If False, bandwidths are in nm.
    Centers λ_s, λ_i are always returned in nm.
    Merged band: λ_s = λ_i = center, and both bandwidths = full 3-dB band.
    """
    n = len(V_arr)
    λ_s, λ_i, gs_bw, gi_bw, df_s, df_i = (np.full(n, np.nan) for _ in range(6))

    f_THz = f_2d.m_as(u.THz) if hasattr(f_2d, "m_as") else np.asarray(f_2d, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        G_dB = 10 * np.log10(np.asarray(G_2d, dtype=float))
    G_dB = np.nan_to_num(G_dB, nan=0.0, posinf=0.0, neginf=0.0)

    # Unit conversions (Tidy3D C_0 is in µm/s)
    to_nm = lambda f: C_0 / (np.asarray(f, dtype=float) * 1e12) * 1e3    # THz -> nm
    to_k  = lambda f: np.asarray(f, dtype=float) * 1e12 / (C_0 * 1e-4)   # THz -> cm^-1

    if wavenumber:
        to_x, bw_unit = to_k, u.cm**-1
        x_label, x_lim, bw_fmt = r"Wavenumber (cm$^{-1}$)", (1e7 / xlim_λ[1], 1e7 / xlim_λ[0]), r"{:.0f} cm$^{{-1}}$"
    else:
        to_x, bw_unit = to_nm, u.nm
        x_label, x_lim, bw_fmt = "Wavelength (nm)", xlim_λ, "{:.0f} nm"

    def width(fa, fb):
        """3-dB width in the output unit; NaN if either edge is missing."""
        return np.abs(to_x(fb) - to_x(fa))

    def mark_edges(ax, fa, fb, level):
        """Scatter the 3-dB points and label the bandwidth."""
        xs = np.array([fa, fb], dtype=float)
        ok = np.isfinite(xs)
        ax.scatter(to_x(xs[ok]), np.full(ok.sum(), level), color="m", marker="o", zorder=3)
        bw = width(fa, fb)
        # if np.isfinite(bw):
        #     ax.annotate(bw_fmt.format(bw), xy=(to_x(0.5 * (fa + fb)), level),
        #                 xytext=(0, -12), textcoords="offset points",
        #                 ha="center", va="top", fontsize=8, color="m")

    for i in range(n):
        # Ascending f: idler (low f) at low index, signal (high f) at high index
        order = np.argsort(f_THz[i])
        f_row, G_row = f_THz[i][order], G_dB[i][order]
        f = np.linspace(f_row[0], f_row[-1], N_interp)
        G = interp1d(f_row, G_row, kind="cubic")(f)
        λ = to_nm(f)
        x = to_x(f)

        pks, props = find_peaks(G, height=G_thresh)
        if pks.size == 0:
            continue
        heights = props["peak_heights"]

        # Main band: 3-dB region around the tallest peak
        p0 = pks[np.argmax(heights)]
        lvl0 = G[p0] - 3
        jL, jR, fL, fR = _band(f, G, p0, lvl0)

        # Is there a separate second band of comparable height?
        outside = ((pks < jL) | (pks > jR)) & (heights >= G[p0] - max_band_diff)

        if verbose:
            fig, ax = plt.subplots(figsize=(4, 3.4), tight_layout=True)
            ax.plot(x, G, color="b")
            vlab = f"{V_arr[i]:.1f~P}" if hasattr(V_arr[i], "units") else f"{V_arr[i]:.1f} nm"
            ax.set(xlim=x_lim, xlabel=x_label, ylabel="Gain (dB)", title=vlab)
            if wavenumber:   # wavelength reference axis on top
                inv = lambda v: 1e7 / np.where(np.asarray(v) == 0, np.nan, v)
                ax.secondary_xaxis("top", functions=(inv, inv)).set_xlabel("Wavelength (nm)", fontsize=8)

        if not outside.any():
            # ---- Single or merged band ----
            inside = pks[(pks >= jL) & (pks <= jR)]
            pair = None
            if merged_center == "mid" and np.isfinite(fL) and np.isfinite(fR):
                p_c = np.argmin(np.abs(f - 0.5 * (fL + fR)))
            elif inside.size >= 2:
                pair = np.sort(inside[np.argsort(G[inside])[::-1][:2]])   # two tallest, by f
                p_c = pair[0] + np.argmin(G[pair[0]:pair[1] + 1])         # dip between them
            else:
                p_c = p0

            λ_s[i] = λ_i[i] = λ[p_c]
            df_s[i] = df_i[i] = fR - fL
            gs_bw[i] = gi_bw[i] = width(fL, fR)

            if verbose:
                shoulders = pair if pair is not None else [p0]
                ax.scatter(x[shoulders], G[shoulders], color="r", marker="o", zorder=3)
                ax.scatter(x[p_c], G[p_c], color="k", marker="o", zorder=3)
                mark_edges(ax, fL, fR, lvl0)
            continue

        # ---- Two separate bands ----
        p1 = pks[outside][np.argmax(heights[outside])]
        p_i, p_s = np.sort([p0, p1])                                      # p_i < p_s
        p_dip = p_i + np.argmin(G[p_i:p_s + 1])

        lvl_i, lvl_s = G[p_i] - 3, G[p_s] - 3
        _, _, iL, iR = _band(f, G, p_i, lvl_i, 0, p_dip)
        _, _, sL, sR = _band(f, G, p_s, lvl_s, p_dip, N_interp - 1)

        λ_s[i], λ_i[i] = λ[p_s], λ[p_i]
        df_i[i], df_s[i] = iR - iL, sR - sL
        gi_bw[i], gs_bw[i] = width(iL, iR), width(sL, sR)

        if verbose:
            ax.scatter(x[p_s], G[p_s], color="r", marker="o", zorder=3)
            ax.scatter(x[p_i], G[p_i], color="g", marker="o", zorder=3)
            mark_edges(ax, sL, sR, lvl_s)
            mark_edges(ax, iL, iR, lvl_i)

    out = (λ_s * u.nm, λ_i * u.nm, gs_bw * bw_unit, gi_bw * bw_unit)
    return out + (df_s * u.THz, df_i * u.THz) if return_df else out


def get_dispersion(mode_data, λ_query, mode_index=0, verbose=True):
    num_interp = 10000
    # zdw1, zdw2 = [], []

    # Create ω_interp array
    freqs = mode_data.Ex.f.values * u.Hz
    ω = (2 * np.pi * freqs).to(u.rad/u.s)
    ω_query = (2 * np.pi * u.c / λ_query).to(u.rad/u.s)

    β_raw = (mode_data.n_eff.isel(mode_index=mode_index).values * ω/ u.c).to(u.rad/u.m)
    β1_raw = np.gradient(β_raw.m, ω, edge_order=2) # s/m
    D = np.asarray(mode_data.dispersion_raw)[:, mode_index] * u.ps / u.nm / u.km
    wavelength = (u.c / freqs).to(u.nm)
    β2_raw = (-wavelength**2 / (2 * np.pi * C_0 * u.um/u.s) * D).to(u.s**2 / u.m)
    β3_raw = np.gradient(β2_raw, ω, edge_order=2).to(u.s**3 / u.m)
    β4_raw = np.gradient(β3_raw, ω, edge_order=2).to(u.s**4 / u.m)

    # Interpolate β and its derivatives
    β_interp = interp1d(ω, β_raw.m, kind='cubic') 
    β1_interp = interp1d(ω, β1_raw, kind='cubic') 
    β2_interp = interp1d(ω, β2_raw.m, kind='cubic') 
    β3_interp = interp1d(ω, β3_raw.m, kind='cubic') 
    β4_interp = interp1d(ω, β4_raw.m, kind='cubic') 

    # Evaluate the interpolated values at the query frequency
    β = β_interp(ω_query.m) * u.rad/u.m
    β1 = β1_interp(ω_query.m) * u.s/u.m
    β2 = β2_interp(ω_query.m) * u.s**2/u.m
    β3 = β3_interp(ω_query.m) * u.s**3/u.m
    β4 = β4_interp(ω_query.m) * u.s**4/u.m

    # Interpolate D
    D_data = np.asarray(mode_data.dispersion.isel(mode_index=mode_index).squeeze())   # use .sel(mode_index=m) if there are several modes
    order = np.argsort(wavelength)  # Sort ascending
    wavelength, D_data = wavelength[order], D_data[order]
    D_interp = interp1d(wavelength, D_data, kind="cubic")
    λ_interp = np.linspace(wavelength[0], wavelength[-1], num_interp)

    # Evaluate the interpolated D at the query wavelength
    D = D_interp(λ_query.to(u.nm).m) * u.ps / u.nm / u.km

    # Find and append zdw
    zdw_inds = np.where(np.diff(np.sign(D_interp(λ_interp))))[0]
    if zdw_inds.shape[0] == 0:
        zdw1 = np.nan
        zdw2 = np.nan
    elif zdw_inds.shape[0] == 1:
        zdw1 = λ_interp[zdw_inds]
        zdw2 = np.nan
    elif zdw_inds.shape[0] == 2:
        zdw1 = λ_interp[zdw_inds[0]]
        zdw2 = λ_interp[zdw_inds[1]]
    else:
        zdw1 = np.nan
        zdw2 = np.nan

    dispersion = dict(
        β=β,
        β1=β1.to(u.fs/u.m),
        β2=β2.to(u.fs**2/u.m),
        β3=β3.to(u.fs**3/u.m),
        β4=β4.to(u.fs**4/u.m),
        D=D,
        zdw1=zdw1,
        zdw2=zdw2
    )

    if verbose:
        # Print each key-value pair in the dispersion dictionary
        for key, value in dispersion.items():
            print(f"{key}: {value:.4e}")

    return dispersion

    
def get_GVM(mode_data, λ1, λ2, mode_index=0):
    dispersion1 = get_dispersion(mode_data, λ_query=λ1, mode_index=mode_index, verbose=False)
    dispersion2 = get_dispersion(mode_data, λ_query=λ2, mode_index=mode_index, verbose=False)
    GVM = np.abs((dispersion1['β1'] - dispersion2['β1']).to(u.fs/u.m))
    return GVM

#%% from hdf5_utils.py
timestamp_format = '%Y-%m-%d-%H-%M-%S'  # used by `datetime.strftime` in `new_timestamp()`

def new_timestamp():
    return datetime.strftime(datetime.now(),timestamp_format)

"""
HDF5 utilities for unitful quantities and arrays
"""
def dump_hdf5(ds,fpath,open_mode='a'):
    with h5py.File(fpath, open_mode) as f:
        for k,v in ds.items():
            print("dumping item: " + k)
            try:
                units = v.units
                v = v.m
            except:
                units = False
            if type(v) is ndarray:
                h5_ds = f.create_dataset(k,
                                        v.shape,
                                        dtype=v.dtype,
                                        data=v,
                                        compression='gzip',
                                        )
                if units:
                    h5_ds.attrs['units'] = str(units)
            else:  #
                if type(v) is list:
                    for ind,item in enumerate(v):
                        try:
                            item_units = item.units
                            item_val = item.m
                        except:
                            item_units = False
                        if item_units:
                            v[ind] = (item_val,str(item_units))
                if units:
                    print("non-array, non-list item with units:")
                    print(units)
                    # f.attrs[k] = (v,str(units))
                    f.attrs[k] = v
                    f.attrs["_".join([k,"units"])] = str(units)
                else:
                    print("non-array, non-list item without units")
                    f.attrs[k] = v
        f.flush()

def load_hdf5(fpath=None,dir=None,filter=None,sim_index=None, verbose=True):
    if fpath is None:
        # sim_id = ''.join(str(ind)+'-' for ind in self.param_index_combinations[sim_index])[:-1]
        file_list =  glob(os.path.normpath(dir)+os.path.normpath('/'+ sim_id + '*'))
        fpath = max(file_list,key=os.path.getctime)
    print('loading file: ' + os.path.basename(fpath))
    # with open(fpath, "rb") as f:
    #     ds = pickle.load(f)
    # for k,v in ds.items():
    #     try:
    #         ds[k] = u.Quantity.from_tuple(v)
    #     except:
    #         ds[k] = v
    ds = {}
    with h5py.File(fpath, "r") as f:
        for h5_ds_name in f:
            print('importing ' + h5_ds_name + '...')
            ds[h5_ds_name] = _load_hdf5_item(f[h5_ds_name])
        for key,val in f.attrs.items():
            if verbose:
                print('importing attr ' + key + '...')
            # try:
            #     ds[key] = u.Quantity.from_tuple(val)
            # except:
            #     ds[key] = val
            if "_".join([key,"units"]) in f.attrs.keys():
                units_str = str(f.attrs["_".join([key,"units"])])
                if verbose:
                    print(units_str)
                ds[key] = u.Quantity(val,units_str)
            elif key.split("_")[-1]=="units":
                pass
            else:
                ds[key] = val
    return ds

def _load_hdf5_item(item):
    if issubclass(type(item),h5py.Group):
        ds = {subname: _load_hdf5_item(item[subname]) for subname in item}
        for key,val in item.attrs.items():
            try:
                ds[key] = u.Quantity.from_tuple(val)
            except:
                ds[key] = val
        return ds
    else:
        if 'units' in item.attrs:
            # ds = Q_(item[()],item.attrs['units'])

            try:
                ds = Q_(item[()],item.attrs['units'])
            except:
                ds = item[()]
            return ds
        else:
            return item[()]

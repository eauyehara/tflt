import tidy3d as td
from tidy3d.constants import C_0
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import matplotlib.cm as cm
from matplotlib import colors
plt.rcParams['font.size'] = 14


DEFAULT_SAVE_PATH = Path("MIT Dropbox/Elise Uyehara/POE/SiN_OPA/simulations")


def plot_mode_evolution(mode_data, simulation=None, mode_ind=0, freq_inds=[], scale='linear', sname=None, spath=DEFAULT_SAVE_PATH, vmin=None, vmax=None, cmap='jet', plot_eps_axis=(None, 0, None)):
    """
    scale: 'linear' or 'dB'
    sname: figure save name - saves figure if not None
    plot_eps_axis - propagation axis - plane where to plot epsilon in simulation.plot_structures_eps()
    *
    """
    f = mode_data.dispersion_raw.f.values

    if len(freq_inds)==0:
        wavelengths = C_0 / f
        freq_inds = np.arange(0, len(wavelengths), 1)

    else:
        wavelengths = C_0 / f[freq_inds]

    fig, ax = plt.subplots(2,wavelengths.shape[0],figsize=(16,5), tight_layout=True)

    for wav_ind, wav in enumerate(wavelengths):
        if scale=='dB':
            abs_Ex = 10*np.log10(mode_data.Ex.isel(mode_index=mode_ind, f=freq_inds[wav_ind], drop=True).squeeze().abs.T**2)
            abs_Ez = 10*np.log10(mode_data.Ez.isel(mode_index=mode_ind, f=freq_inds[wav_ind], drop=True).squeeze().abs.T**2)
        elif scale=='linear':
            abs_Ex = mode_data.Ex.isel(mode_index=mode_ind, f=freq_inds[wav_ind], drop=True).squeeze().abs.T
            abs_Ez = mode_data.Ez.isel(mode_index=mode_ind, f=freq_inds[wav_ind], drop=True).squeeze().abs.T

        fig.suptitle(f"mode {mode_ind}")
         
        # abs(mode_data.Ex.isel(mode_index=0, f=wav_ind)).plot(x="x", y="z", ax=ax[0,index], cmap="magma")
        # ax[0,wav_ind].imshow(abs_Ex,cmap="magma",origin="lower", vmin=vmin, vmax=vmax)
        pcm = ax[0,wav_ind].pcolormesh(mode_data.Ex.x.values, mode_data.Ex.z.values, abs_Ex, cmap=cmap, vmin=vmin, vmax=vmax)
        ax[0,wav_ind].set_xticklabels([])
        ax[0,wav_ind].set_xticks([])
        ax[0,wav_ind].set_yticklabels([])
        ax[0,wav_ind].set_yticks([])
        #plot structure
        if simulation is not None:
            simulation.plot_structures_eps(freq=f[freq_inds[wav_ind]], cbar=False, alpha=0.4, reverse=True, ax=ax[0,wav_ind], x=plot_eps_axis[0], y=plot_eps_axis[1], z=plot_eps_axis[2])
        ax[0,wav_ind].set_title(f" λ={wav: 2.2f} μm \n $n_{{eff}}$={np.asarray(mode_data.n_eff[wav_ind, mode_ind]) : 2.4f}", size="medium")
            
        # abs(mode_data.Ez.isel(mode_index=0, f=wav_ind)).plot(x="x", y="z", ax=ax[1,index], cmap="magma")
        # ax[1,wav_ind].imshow(abs_Ez,cmap="magma",origin="lower", vmin=vmin, vmax=vmax)
        pcm = ax[1,wav_ind].pcolormesh(mode_data.Ex.x.values, mode_data.Ex.z.values, abs_Ez, cmap=cmap, vmin=vmin, vmax=vmax)
        ax[1,wav_ind].set_xticklabels([])
        ax[1,wav_ind].set_xticks([])
        ax[1,wav_ind].set_yticklabels([])
        ax[1,wav_ind].set_yticks([])
        if simulation is not None:
            simulation.plot_structures_eps(freq=f[freq_inds[wav_ind]], cbar=False, alpha=0.4, reverse=True, ax=ax[1,wav_ind], x=plot_eps_axis[0], y=plot_eps_axis[1], z=plot_eps_axis[2])
        ax[1,wav_ind].set_title("")

    ax[0, 0].set_ylabel("$E_x$")
    ax[1, 0].set_ylabel("$E_z$")
    plt.show()

    if sname is not None:
        fpath = spath / Path(sname)
        fig.savefig(fpath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {fpath}")
    return fig


def plot_mode(mode_data, simulation=None, field='Ex', mode_ind=0, freq_ind=0, scale='linear', spath=DEFAULT_SAVE_PATH, sname=None, vmin=None, vmax=None, cmap='jet', plot_eps_axis=(None, 0, None)):
    """
    mode_data: not list
    field: 'Ex' or 'Ez' - ignored if mode_ind is None (plots both fields)
    scale: 'linear' or 'dB'
    sname: figure save name - saves figure if not None
    plot_eps_axis - propagation axis - plane where to plot epsilon in simulation.plot_structures_eps()
    *
    """
    f = mode_data.dispersion_raw.f.values
    wavelength = C_0 / f[freq_ind]

    if mode_ind is None:
        num_modes = mode_data.n_eff.shape[1]
        num_rows = 2 #polarizations
        num_cols = num_modes
    else:
        num_modes = 1
        num_rows = 1
        num_cols = 1

    fig, axes = plt.subplots(num_rows, num_cols, figsize = (5*num_cols, 4*num_rows), tight_layout=True)
    if mode_ind is None:
        mode_ind = np.arange(0, num_modes, 1)
    else:
        mode_ind = [mode_ind]
    
    fig.suptitle(f"λ={wavelength: 2.2f} μm")
    for m_ind in mode_ind:
        if scale=='dB':
            abs_Ex = 10*np.log10(mode_data.Ex.isel(mode_index=m_ind, f=freq_ind, drop=True).squeeze().abs.T**2)
            abs_Ez = 10*np.log10(mode_data.Ez.isel(mode_index=m_ind, f=freq_ind, drop=True).squeeze().abs.T**2)
        elif scale=='linear':
            abs_Ex = mode_data.Ex.isel(mode_index=m_ind, f=freq_ind, drop=True).squeeze().abs.T
            abs_Ez = mode_data.Ez.isel(mode_index=m_ind, f=freq_ind, drop=True).squeeze().abs.T

        if num_modes == 1:
            if field=='Ex':
                E = abs_Ex
                ylabel = "$E_x$"
            elif field=='Ez':
                E = abs_Ez
                ylabel = "$E_z$"
            
            fig.suptitle(f"mode {m_ind}")
            pcm = axes.pcolormesh(mode_data.Ex.x.values, mode_data.Ex.z.values, E, cmap=cmap, vmin=vmin, vmax=vmax)
            axes.set_ylabel(ylabel)
            fig.colorbar(pcm, ax=axes)

            #plot structure
            if simulation is not None:
                ax = simulation.plot_structures_eps(
                        freq=f[freq_ind],
                        cbar=False,
                        alpha=0.4,
                        reverse=True,
                        ax=axes,
                        x=plot_eps_axis[0],
                        y=plot_eps_axis[1],
                        z=plot_eps_axis[2]
                    )
            try:
                axes.set_title(f" λ={wavelength: 2.2f} μm \n $n_{{eff}}$={np.asarray(mode_data.n_eff[freq_ind, m_ind].values[0]) : 2.4f}", size="medium")
            except:
                axes.set_title(f" λ={wavelength: 2.2f} μm \n $n_{{eff}}$={np.asarray(mode_data.n_eff[freq_ind, m_ind].values) : 2.4f}", size="medium")
            
        else: #num_modes > 1
            for row in range(num_rows):
                if row == 0: # Ex
                    pcm = axes[row,m_ind].pcolormesh(mode_data.Ex.x.values, mode_data.Ex.z.values, abs_Ex, cmap=cmap, vmin=vmin, vmax=vmax)
                    ylabel = "$E_x$"
                elif row == 1: # Ez
                    pcm = axes[row,m_ind].pcolormesh(mode_data.Ex.x.values, mode_data.Ex.z.values, abs_Ez, cmap=cmap, vmin=vmin, vmax=vmax)
                    ylabel = "$E_z$"
                
                fig.colorbar(pcm, ax=axes[row,m_ind])
            
                # plot structure
                if simulation is not None:
                    ax = simulation.plot_structures_eps(
                        freq=f[freq_ind],
                        cbar=False,
                        alpha=0.4,
                        reverse=True,
                        ax=axes[row,m_ind],
                        x=plot_eps_axis[0],
                        y=plot_eps_axis[1],
                        z=plot_eps_axis[2]
                        )
                    
            # ax.set_title(f"λ={wavelength: 0.2f} μm")
                if m_ind == 0:
                    axes[row, m_ind].set_ylabel(ylabel)
                try:
                    axes[row,m_ind].set_title(f" mode {m_ind} \n $n_{{eff}}$={np.asarray(mode_data.n_eff[freq_ind, m_ind].values[0]) : 2.4f}", size="medium")
                except:
                    axes[row,m_ind].set_title(f" mode {m_ind} \n $n_{{eff}}$={np.asarray(mode_data.n_eff[freq_ind, m_ind].values) : 2.4f}", size="medium")
        
    plt.show()
            
    if sname is not None:
        fpath = spath / Path(sname)
        fig.savefig(fpath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {fpath}")
    return fig



def plot_mode_info(mode_data_list: list, mode_index=0, spath=DEFAULT_SAVE_PATH, sname=None, label='', sort_TE=False, ylim=None, xlim=None, cmap: list = [cm.spring, cm.winter], fig=None, ax=None):
    """
    Plots n_eff, mode_area, and Dispersion parameter vs wavelength for specified modes on the same axis: 3x1 subplots
    mode_data_list: list of mode_data to compare
    mode_index: nested list of mode_indices to plot from each element in mode_data
    cmap: list of colormaps to use (TE_map, TM_map)
    *
    """
    try: # check if mode_index. if not, make it a list
        len(mode_index)
    except: 
        mode_index = [mode_index]

    try: # check if mode_data_list is list. if not, make it a list
        len(mode_data_list)
    except:
        mode_data_list = [mode_data_list]

    try: # check if cmap is list. if not, make it a list
        len(cmap)
    except:
        cmap = [cmap]

    if fig is None and ax is None:
        if sort_TE:
            fig, ax = plt.subplots(3,1, figsize=(6,8), tight_layout=True)
        else:
            fig, ax = plt.subplots(3, 1, figsize=(8,8), tight_layout=True)

    for file_ind, mode_data in enumerate(mode_data_list):
        f = mode_data.n_eff.f.values
        wavelength = C_0 / f

        if sort_TE:
            TE_modes, TM_modes = sort_modes(mode_data)

            for mode_ind in mode_index:
                TE_color = cmap[0](mode_ind/(len(TE_modes)))
                TM_color = cmap[0](mode_ind/(len(TM_modes)))
                if mode_ind in TE_modes:
                    ax[0].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=TE_color, label='TE')
                    ax[1].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=TE_color, label='TE')
                    ax[2].plot(wavelength, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=TE_color, label='TE') 
                elif mode_ind in TM_modes:
                    ax[0].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=TM_color, label='TM')
                    ax[1].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=TM_color, label='TM')
                    ax[2].plot(wavelength, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=TM_color, label='TM')
                ax[0].set_xlabel("Wavelength (nm)")
                ax[0].set_ylabel("$n_{eff}$")
                ax[1].set_xlabel("Wavelength (nm)")
                ax[1].set_xlim(xlim) if xlim is not None else None
                ax[1].set_ylabel("Mode area $(\mu m^2)$")
                ax[2].set_xlabel("Wavelength (nm)")
                ax[2].set_ylabel("D $(ps/(nm \cdot km))$")
                # ax[2].axhline(0, linestyle='--', color='silver')
                ax[2].set_ylim(ylim) if ylim is not None else None
                ax[2].set_xlim(xlim) if xlim is not None else None
        else:
            for mode_ind in mode_index:
                color = cmap[0](mode_ind/(len(mode_index)))
                ax[0].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                ax[0].set_xlabel("Wavelength (nm)")
                ax[0].set_ylabel("$n_{eff}$")
                ax[0].set_title(f"Mode {mode_ind}")
                ax[0].set_xlim(xlim) if xlim is not None else None
                ax[1].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                ax[1].set_xlabel("Wavelength (nm)")
                ax[1].set_ylabel("Mode area $(\mu m^2)$")
                ax[1].set_xlim(xlim) if xlim is not None else None
                ax[1].set_title(f"Mode {mode_ind}")
                ax[2].plot(wavelength*1e3, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                ax[2].set_xlabel("Wavelength (nm)")
                ax[2].set_ylabel("D $(ps/(nm \cdot km))$")
                # ax[2].axhline(0, linestyle='--', color='silver')
                ax[2].set_title(f"Mode {mode_ind}")
                ax[2].set_ylim(ylim) if ylim is not None else None
                ax[2].set_xlim(xlim) if xlim is not None else None
    plt.show()
    if sname is not None:
        fpath = spath / Path(sname)
        fig.savefig(fpath, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {fpath}")

    return fig, ax


def sort_modes(mode_data):
    """
    Sort modes into TE and TM based on TE (Ex) fraction 
    Add wavelength dependence later for instances of failed mode tracking
    *
    """
    TE_modes = []
    TM_modes = []
    num_modes = mode_data.n_eff.shape[1]
    for mode_ind in range(num_modes):
        TE_fraction = np.mean(mode_data.modes_info.isel(mode_index=mode_ind)["TE (Ex) fraction"].values)
        if TE_fraction > 0.5:
            TE_modes.append(mode_ind)
        else:
            TM_modes.append(mode_ind)
    return TE_modes, TM_modes


def plot_dispersion(mode_data_list: list, mode_index=None, sort_TE=False, spath=DEFAULT_SAVE_PATH, save_fig=False, label='', ylim=None, fig_label='', xlim=None, colorbar=False, colorbar_vals: list=None):
    """
    sort_modes: if True, sort TE and TM
    """
    if mode_index is None: #assume same number of modes in each sim in mode_data_list
        num_subx = mode_data[0].n_eff.shape[1]
    else:
        num_subx = len(mode_index)
        
    fig, ax = plt.subplots(1, num_subx, figsize=(4*num_subx,3), tight_layout=True)

    # need to normalize because color maps are defined in [0, 1] (if using colorbar)
    if colorbar_vals is not None:
        norm = colors.Normalize(colorbar_vals[0], colorbar_vals[-1])
        
    cmap = cm.inferno
    
    for file_ind, mode_data in enumerate(mode_data_list):
        if colorbar_vals is None:
            color = cmap(file_ind/(len(mode_data_list)))
        else:
            color = cmap(norm(colorbar_vals[file_ind]))
        f = mode_data.n_eff.f.values
        num_modes = mode_data.n_eff.shape[1]
        wavelength = C_0 / f
        fig_descrip = f'dispersion_{wavelength[0]:2.2f}-{wavelength[-1]:2.2f}um_{fig_label}.png'
        
        if sort_TE:
            TE_modes, TM_modes = sort_modes(mode_data)
            for mode_ind in range(num_modes) if mode_index is None else mode_index:
                if mode_ind in TE_modes:
                    ax[0].set_title(f"TE Modes")
                    ax[0].plot(wavelength*1e3, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                    ax[0].set_xlabel("Wavelength (nm)")
                    ax[0].set_ylabel("D $(ps/(nm \cdot km))$")
                    ax[0].axhline(0, linestyle='--', color='silver')
                    ax[0].set_title(f"TE Modes")
                    if ylim is not None:
                        ax[0].set_ylim(ylim)
                    if xlim is not None:
                        ax[0].set_xlim(xlim)
                elif mode_ind in TM_modes:
                    ax[1].set_title(f"TM Modes")
                    ax[1].plot(wavelength*1e3, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                    ax[1].set_xlabel("Wavelength (nm)")
                    ax[1].set_ylabel("D $(ps/(nm \cdot km))$")
                    ax[1].axhline(0, linestyle='--', color='silver')
                    ax[1].set_title(f"TM Modes")
                    if ylim is not None:
                        ax[1].set_ylim(ylim)
                    if xlim is not None:
                        ax[1].set_xlim(xlim)
                ax[2].axis('off')
        else:
            for mode_ind in range(num_modes) if mode_index is None else mode_index:
                if num_subx > 1:
                    ax[mode_ind].set_title(f"Mode {mode_ind}")
                    ax[mode_ind].plot(wavelength*1e3, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                    ax[mode_ind].set_xlabel("Wavelength (nm)")
                    ax[mode_ind].set_ylabel("D $(ps/(nm \cdot km))$")
                    ax[mode_ind].axhline(0, linestyle='--', color='silver')
                    ax[mode_ind].set_title(f"Mode {mode_ind}")
                    if ylim is not None:
                        ax[mode_ind].set_ylim(ylim)
                    if xlim is not None:
                        ax[mode_ind].set_xlim(xlim)
                else:
                    ax.set_title(f"Mode {mode_ind}")
                    ax.plot(wavelength*1e3, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
                    ax.set_xlabel("Wavelength (nm)")
                    ax.set_ylabel("D $(ps/(nm \cdot km))$")
                    ax.axhline(0, linestyle='--', color='silver')
                    ax.set_title(f"Mode {mode_ind}")
                    if ylim is not None:
                        ax.set_ylim(ylim)
                    if xlim is not None:
                        ax.set_xlim(xlim)   
    if colorbar:
        fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax[mode_ind])
    if label[0] is not None:  
        plt.legend()
    plt.show()
    if save_fig:
        fpath = spath / Path(fig_descrip)
        fig.savefig(fpath, dpi=300, bbox_inches='tight')
        print(f"Figure saved as {fig_descrip}")

    return fig, ax


def plot_mode_crossings(mode_data, mode_indices=None, spath=DEFAULT_SAVE_PATH, save_fig=False, label=''):
    """
    # mode_data: single mode data object?
    Plot n_eff of all (specified) modes on same axis
    """
    fig, ax = plt.subplots(1,1, figsize=(4,3), tight_layout=True)
    cmap = cm.inferno
    num_modes = mode_data.n_eff.shape[1]
    f = mode_data.n_eff.f.values
    wavelength = C_0 / f
    fig_descrip = f'mode_crossings_{wavelength[0]: 2.2f}-{wavelength[-1]: 2.2f}um_{label}.png'

    for mode_ind in range(num_modes) if mode_indices is None else mode_indices:
        color = cmap(mode_ind/(num_modes))
        ax.plot(wavelength, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=color, label=f"Mode {mode_ind}")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("$n_{eff}$")
        ax.set_title(f"Mode crossings")
        plt.legend()
    plt.show()
    if save_fig:
        if spath is not None:
            fpath = spath / Path(fig_descrip)
        else:
            fpath = Path(fig_descrip)
        fig.savefig(fpath, dpi=300, bbox_inches='tight')
        print(f"Figure saved as {fig_descrip}")

    return fig


# def plot_mode_info(mode_data_list: list, mode_index=0, spath=DEFAULT_SAVE_PATH, sname=None, label='', sort_TE=False, ylim=None, xlim=None, cmap=cm.magma):
#     """
#     Plots n_eff, mode_area, and Dispersion parameter vs wavelength for specified modes
#     """
#     try: # check if mode_index, mode_data_list is list. if not, make it a list
#         len(mode_index)
#         len(mode_data_list)
#     except:
#         mode_index = [mode_index]
#         mode_data_list = [mode_data_list]

#     if sort_TE:
#         fig, ax = plt.subplots(3,2, figsize=(8,8), tight_layout=True)
#     else:
#         fig_w = int(len(mode_index)*4)
#         fig, ax = plt.subplots(3,len(mode_index), figsize=(fig_w,8), tight_layout=True)

#     for file_ind, mode_data in enumerate(mode_data_list):
#         color = cmap(file_ind/(len(mode_data_list)))
#         f = mode_data.n_eff.f.values
#         wavelength = C_0 / f
#         if sort_TE:
#             TE_modes, TM_modes = sort_modes(mode_data)
#             for mode_ind in mode_index:
#                 if mode_ind in TE_modes:
#                     ax[0,0].set_title(f"TE Modes")
#                     ax[0,0].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[0,0].set_xlabel("Wavelength (nm)")
#                     ax[0,0].set_ylabel("$n_{eff}$")
#                     # ax[0,0].legend(leg_str)
#                     ax[1,0].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[1,0].set_xlabel("Wavelength (nm)")
#                     ax[1,0].set_ylabel("Mode area $(\mu m^2)$")
#                     # ax[1,0].set_ylim((0,100))
#                     ax[1,0].set_xlim(xlim) if xlim is not None else None
#                     # ax[1,0].legend(leg_str)
#                     ax[2,0].plot(wavelength, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[2,0].set_xlabel("Wavelength (nm)")
#                     ax[2,0].set_ylabel("D $(ps/(nm \cdot km))$")
#                     ax[2,0].axhline(0, linestyle='--', color='silver')
#                     ax[2,0].set_ylim(ylim) if ylim is not None else None
#                     ax[2,0].set_xlim(xlim) if xlim is not None else None
#                     # ax[2,mode_ind].legend(leg_str)
#                 elif mode_ind in TM_modes:
#                     ax[0,1].set_title(f"TM Modes")
#                     ax[0,1].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[0,1].set_xlabel("Wavelength (nm)")
#                     ax[0,1].set_ylabel("$n_{eff}$")
#                     ax[0,1].set_xlim(xlim) if xlim is not None else None
#                     ax[1,1].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[1,1].set_xlabel("Wavelength (nm)")
#                     ax[1,1].set_ylabel("Mode area $(\mu m^2)$")
#                     ax[1,1].set_xlim(xlim) if xlim is not None else None
#                     # ax[1,0].set_ylim((0,100))
#                     # ax[1,0].legend(leg_str)
#                     ax[2,1].plot(wavelength, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[2,1].set_xlabel("Wavelength (nm)")
#                     ax[2,1].set_ylabel("D $(ps/(nm \cdot km))$")
#                     ax[2,1].axhline(0, linestyle='--', color='silver')
#                     ax[2,1].set_ylim(ylim) if ylim is not None else None
#                     ax[2,1].set_xlim(xlim) if xlim is not None else None
#         else:
#             if len(mode_index) > 1:
#                 for mode_ind in mode_index:
#                     ax[0,mode_ind].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[0,mode_ind].set_xlabel("Wavelength (nm)")
#                     ax[0,mode_ind].set_ylabel("$n_{eff}$")
#                     ax[0,mode_ind].set_title(f"Mode {mode_ind}")
#                     ax[0,mode_ind].set_xlim(xlim) if xlim is not None else None
#                     # ax[0,mode_ind].legend(leg_str)
#                     ax[1,mode_ind].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[1,mode_ind].set_xlabel("Wavelength (nm)")
#                     ax[1,mode_ind].set_ylabel("Mode area $(\mu m^2)$")
#                     ax[1,mode_ind].set_xlim(xlim) if xlim is not None else None
#                     # ax[1,mode_ind].set_ylim((0,100))
#                     ax[1,mode_ind].set_title(f"Mode {mode_ind}")
#                     ax[2,mode_ind].plot(wavelength, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                     ax[2,mode_ind].set_xlabel("Wavelength (nm)")
#                     ax[2,mode_ind].set_ylabel("D $(ps/(nm \cdot km))$")
#                     ax[2,mode_ind].axhline(0, linestyle='--', color='silver')
#                     ax[2,mode_ind].set_title(f"Mode {mode_ind}")
#                     ax[2,mode_ind].set_ylim(ylim) if ylim is not None else None
#                     ax[2,mode_ind].set_xlim(xlim) if xlim is not None else None
#             else:
#                 mode_ind = mode_index[0]
#                 ax[0].plot(wavelength*1e3, np.asarray(mode_data.n_eff[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                 ax[0].set_xlabel("Wavelength (nm)")
#                 ax[0].set_ylabel("$n_{eff}$")
#                 ax[0].set_title(f"Mode {mode_ind}")
#                 ax[0].legend()
#                 ax[0].set_xlim(xlim) if xlim is not None else None
#                 ax[1].plot(wavelength*1e3, np.asarray(mode_data.mode_area[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                 ax[1].set_xlabel("Wavelength (nm)")
#                 ax[1].set_ylabel("Mode area $(\mu m^2)$")
#                 ax[1].legend()
#                 ax[1].set_xlim(xlim) if xlim is not None else None
#                 # ax[1].set_ylim((0,40))
#                 ax[1].set_title(f"Mode {mode_ind}")
#                 ax[2].plot(wavelength*1e3, np.asarray(mode_data.dispersion_raw[:, mode_ind]), marker='.', color=color, label=label[file_ind] if len(label)>0 else None)
#                 ax[2].set_xlabel("Wavelength (nm)")
#                 ax[2].set_ylabel("D $(ps/(nm \cdot km))$")
#                 ax[2].axhline(0, linestyle='--', color='silver')
#                 ax[2].set_title(f"Mode {mode_ind}")
#                 ax[2].legend()
#                 ax[2].set_ylim(ylim) if ylim is not None else None
#                 ax[2].set_xlim(xlim) if xlim is not None else None
#         # plt.legend()
#     plt.show()
#     if sname is not None:
#         fpath = spath / Path(sname)
#         fig.savefig(fpath, dpi=300, bbox_inches='tight')
#         print(f"Figure saved to {fpath}")

#     return fig
    
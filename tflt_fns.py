#%%
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tidy3d as td
from tidy3d.constants import C_0
from tidy3d.plugins import waveguide
from tidy3d.plugins.mode import ModeSolver
from tidy3d.plugins.dispersion import FastDispersionFitter
from plot_fns import *

# Local modesolve
# from tidy3d.plugins.mode import ModeSolver
# Web modesolve
import tidy3d.web as web
from tidy3d.plugins.mode.web import run as run_mode_solver

# Axis convention: Aligning simulation axis to LT crytal axes
DEFAULT_SAVE_PATH = Path.home() / "sim_data"


def load_lithium_tantalate(
    model, 
    medium_name,   #"OMedaSemi_tflt",  # "OMedaSemi_LTOI", "Bond_bulk"
    verbose = False,
    save_medium = False,
):
    """
    Load lithium tantalate data of specified model ("Abedin-VASE", "Bond_bulk") fit dispersion models.
    """
    if model == "Bond_bulk":
        e_csv_path = Path.cwd() / "material_data" / "Bond-e.csv"
        o_csv_path = Path.cwd() / "material_data" / "Bond-o.csv"

        e_data = np.loadtxt(e_csv_path, delimiter=',', skiprows=1)
        wvl_e_um = e_data[:, 0]
        ne_data = e_data[:, 1]
        ke_data = e_data[:, 2]

        o_data = np.loadtxt(o_csv_path, delimiter=',', skiprows=1)
        wvl_o_um = o_data[:, 0]
        no_data = o_data[:, 1]
        ko_data = o_data[:, 2]

    elif model == "Abedin-VASE":
        # Abedin and Ito (1996)
        def sellmeier_abedin(wl_um, T_C, A1, A2, A3, A4, B1, B2, B3):
            wl2 = np.asarray(wl_um, dtype=float)**2
            F = (T_C - 25.0) * (T_C + 25.0 + 546.0)
            return np.sqrt(A1 + (A2 + B1 * F) / (wl2 - (A3 + B2 * F)**2) + B3 * F + A4 * wl2)

        # ISN VASE (Sagar) 11/4/26 - AOI (60, 65, 70) 
        no_abedin_coeff = dict(A1=4.520347, A2=0.0847522, A3=0.19876, A4=-0.022328, B1=-9.66449e-09, B2=8.815e-08, B3=4.25637e-08)
        ne_abedin_coeff = dict(A1=4.527220, A2=0.0844313, A3=0.20344, A4=-0.021587, B1=1.72995e-07, B2=-4.7733e-07, B3=-8.31467e-08)
        
        wl_um = np.linspace(0.400, 1.7, 1000)
        T_C = 25
        no_data = sellmeier_abedin(wl_um=wl_um, T_C=T_C, A1=no_abedin_coeff["A1"], A2=no_abedin_coeff["A2"], A3=no_abedin_coeff["A3"], A4=no_abedin_coeff["A4"], B1=no_abedin_coeff["B1"], B2=no_abedin_coeff["B2"], B3=no_abedin_coeff["B3"])
        ne_data = sellmeier_abedin(wl_um=wl_um, T_C=T_C, A1=ne_abedin_coeff["A1"], A2=ne_abedin_coeff["A2"], A3=ne_abedin_coeff["A3"], A4=ne_abedin_coeff["A4"], B1=ne_abedin_coeff["B1"], B2=ne_abedin_coeff["B2"], B3=ne_abedin_coeff["B3"])
        ke_data = np.zeros(ne_data.shape)
        ko_data = np.zeros(no_data.shape)
        wvl_e_um = wl_um
        wvl_o_um = wl_um

    else:
        print("Invalid material model")

    # Create and fit the dispersion model
    fitter_e = FastDispersionFitter(
        wvl_um=wvl_e_um,
        n_data=ne_data,
        k_data=ke_data,
        wvl_range=(np.min(wvl_e_um), np.max(wvl_e_um)),
    )

    fitter_o = FastDispersionFitter(
        wvl_um=wvl_o_um,
        n_data=no_data,
        k_data=ko_data,
        wvl_range=(np.min(wvl_o_um), np.max(wvl_o_um)),
    )

    # Extract the optimized dispersive Medium for your Tidy3D simulation
    LT_e, rms_error_e = fitter_e.fit()
    LT_o, rms_error_o = fitter_o.fit()

    # Create an anisotropic medium for lithium tantalate
    LT_xcut = td.AnisotropicMedium(
        xx = LT_e, # crystal z axis - e
        yy = LT_o, # crystal y axis - o
        zz = LT_o # crystal x axis - o
    )

    if verbose:
        f_start = C_0 / np.max(wvl_e_um)
        f_end = C_0 / np.min(wvl_e_um) 
        f = np.linspace(f_start, f_end, 10000)
        λ = C_0 / f 

        n_e = np.sqrt(np.real(LT_e.eps_model(f)))
        n_o = np.sqrt(np.real(LT_o.eps_model(f)))

        fig, ax = plt.subplots(1,1, figsize=(4,3), tight_layout=True)
        ax.plot(λ, n_e, label='n_e', color='red')
        ax.plot(λ, n_o, label='n_o', color='orange')
        LT_e.plot(ax=ax)
        LT_o.plot(ax=ax)
        ax.set_xlabel('Wavelength (um)')
        ax.set_ylabel('Refractive Index')
        ax.legend()

        print(f'LT valid wavelength range: {np.min(wvl_e_um): 2.2f} - {np.max(wvl_e_um): 2.2f} um')

    if save_medium:
        LT_xcut.to_file(Path("material_data") / Path(medium_name + ".json"))
    return LT_xcut


try:
    # LT_xcut = td.AnisotropicMedium.from_file(Path("material_data") / Path("Moutzouris_LT.json"))
    # LT_xcut = td.AnisotropicMedium.from_file(Path("material_data") / Path("Bond_LT.json"))
    LT_xcut = td.AnisotropicMedium.from_file(Path("material_data") / Path("Abedin-VASE.json"))
except:
    LT_xcut = load_lithium_tantalate(
        model = "Abedin-VASE", #"OMedaSemi_tflt",  # "OMedaSemi_LTOI", "Bond_bulk"
        verbose = False,
        save_medium = True,
        medium_name = "Abedin-VASE" #"OMedaSemi_Xcut_tflt"
    )

DEFAULT_MATERIALS = {
  "LT": LT_xcut,
  "si3n4": td.material_library["Si3N4"]["Luke2015PMLStable"],
  "sio2": td.material_library["SiO2"]["Horiba"],
  "silicon": td.material_library["cSi"]["Li1993_293K"],
  "air": td.Medium(permittivity=1.0)
}

AXIS_MAP = {'x':0,'y':1,'z':2}

DEFAULT_MODE_SPEC = td.ModeSpec(
  num_modes =  3,
  target_neff = 2.4 #DEFAULT_MATERIALS["si3n4"].nk_model(td.C_0/DEFAULT_WAVELENGTH)[0]
)


#%%  Manual structure and simulation setup for partially etched waveguide and core mesh refinement

def waveguide_structures(
    core_width      =  1.4, # rib top width [μm]
    slab_width      =  None, # slab cladding (top) width [μm] (if None, set to `td.inf`)
    t_core          =  0.6, # core layer thickness [μm]
    # etch_frac       =  1.0, # fractional etch depth into core layer [unitless]
    t_etch          =  0.45, # etch depth into core layer [μm]
    sidewall_angle  =  np.deg2rad(60), # sidewall angle in [radian]
            # 0<sidewall_angle<π/2 specifies a shrinking cross section along the `axis` direction,
                     # and -π/2<sidewall_angle<0 specifies an expanding cross section along the `axis` direction.
    length          =   10.0,   # length of straight waveguide section along ŷ [μm]
    t_box           =   15.0,   # BOX thickness [μm]
    t_subs          =   10.0,   #   substrate thickness [μm] (should extend beyond sim. boundary)
    t_cladding      =   0.0,
    # t_cladbump      =   0.0,   # If t_cladbump > 0, conformal cladding of height t_cladbump with width (2 * core_width / bump_wscale)
    bump_wscale     =   1.5,   # If t_cladbump > 0, conformal cladding of height t_cladbump with width (2 * core_width / bump_wscale)
    # wavelength      = 1.55, # vacuum wavelength of modeled mode [μm]
    epi_axis        =   'z', # epitaxial axis ∈ ('x','y','z')
    mat_core        =   'LT',
    mat_slab        =   'LT',
    mat_subs        =   'sio2', # 'silicon',
    mat_box         =   'sio2',
    mat_cladding    =   'air',
    materials       =   DEFAULT_MATERIALS,
    **kwargs,
):
    """
    Return a list of `tidy3d.Structure` elements comprising a partially etched waveguide cross-section.
    """
    # t_unetch = t_core * (1.0 - etch_frac)  # unetched thickness remaining of top layer
    t_unetch = t_core - t_etch  # unetched thickness remaining of top layer

    h_sidewall_angle = np.pi/2 - sidewall_angle

    if slab_width is None:
        slab_width = td.inf
    else:
        # t_etch = t_core * etch_frac
        width_core_partial_etch = core_width + 2 * np.tan(h_sidewall_angle) * t_etch
        if width_core_partial_etch > slab_width:
            print(f"Warning: Slab top width < core width at partial etch depth. Slab will have no effect.\n\tSlab top width:\t{slab_width:2.5fμm}\n\tCore width at partial etch depth:\t{width_core_partial_etch:2.5f}μm")
    core_params = {
        'axis':    AXIS_MAP[epi_axis], #  Specifies dimension of the planar axis (0,1,2) -> (x,y,z).
        'vertices':   [  #  (x_i,y_i)
            (-core_width/2, -length/2),
            (core_width/2, -length/2),
            (core_width/2, length/2),
            (-core_width/2, length/2),
        ],
        'sidewall_angle':  h_sidewall_angle,
        'reference_plane':'top',
        'slab_bounds':  (0.0,t_core),
        'dilation':   0.0,
    }
    box_params =  {
        'center':  (0.0,0.0,-t_box/2),
        'size':  (td.inf,td.inf,t_box),
    }
    subs_params = {
        'center':  (0.0,0.0,-t_box - t_subs/2),
        'size':  (td.inf,td.inf,t_subs),
    }
    core_geometry    =  td.PolySlab(**core_params)
    box_geometry       =  td.Box(**box_params)
    subs_geometry    =  td.Box(**subs_params)

    core_structure  =  td.Structure(geometry=core_geometry,medium=materials[mat_core],name='core')  
    box_structure    =  td.Structure(geometry=box_geometry,medium=materials[mat_box],name='box')
    subs_structure  =  td.Structure(geometry=subs_geometry,medium=materials[mat_subs],name='subs')

    if t_cladding > 0:
        cladding_params = {
            'center':  (0.0,0.0,(t_cladding/2+t_unetch)),
            'size':  (td.inf,td.inf,t_cladding),
        }
        cladding_geometry  = td.Box(**cladding_params)
        cladding_structure  = td.Structure(geometry=cladding_geometry,medium=materials[mat_cladding],name='cladding')

        cladbump_params = {
            'axis':    AXIS_MAP[epi_axis], #  Specifies dimension of the planar axis (0,1,2) -> (x,y,z).
            'vertices':   [  #  (x_i,y_i)
                (-(core_width + t_cladding)/2, -length/2),
                ((core_width + t_cladding)/2, -length/2),
                ((core_width + t_cladding)/2, length/2),
                (-(core_width + t_cladding)/2, length/2),
            ],
            'sidewall_angle':  h_sidewall_angle,
            'reference_plane':'top',
            'slab_bounds':  (0.0, t_cladding + t_core),
            'dilation':  0.0,
        }
    
        cladbump_geometry = td.PolySlab(**cladbump_params)
        cladbump_structure = td.Structure(geometry=cladbump_geometry,medium=materials[mat_cladding],name='cladbump')
        # structures.append(cladbump_structure)
        structures =  [subs_structure,box_structure,cladding_structure,cladbump_structure,core_structure,]
                
    else:
        structures =  [subs_structure,box_structure,core_structure,]

    # if etch_frac < 1.0:
    if t_etch < t_core:
        slab_params = {
            'center':  (0.0,0.0,t_unetch/2),
            'size':  (td.inf,td.inf,t_unetch),
        }
        slab_geometry  =  td.Box(**slab_params)
        slab_structure =  td.Structure(geometry=slab_geometry,medium=materials[mat_slab],name='slab')
        structures.append(slab_structure)   

    return structures


def _core_mesh_override(
    structures,
    propagation_axis      =   'y', # waveguide propagation axis ∈ ('x','y','z')
    dl         =   (10e-3,10e-3,10e-3), # [μm] (dx,dy,dz) grid spacing in override region
    core_expansion_factor = 1.2,
):
    core_structure =   [ x for x in structures if x.name=='core' ][0]
    core_geometry   =   core_structure.geometry
    (xmin,ymin,zmin),(xmax,ymax,zmax)   = core_geometry.bounds
    x0,y0,z0          =   (xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2
    Dx,Dy,Dz          =   (xmax-xmin), (ymax-ymin), (zmax-zmin)
    Dx_exp,Dy_exp,Dz_exp          =   (Dx*core_expansion_factor),(Dy*core_expansion_factor),(Dz*core_expansion_factor)
    core_center =     (x0,y0,z0)
    if propagation_axis=='y':
        mesh_override = [
            td.MeshOverrideStructure(
                geometry=td.Box(center=core_center, size=(Dx_exp, 0, Dz_exp)),
                dl=dl,
            )
        ]
    elif propagation_axis=='x':
        mesh_override = [
            td.MeshOverrideStructure(
                geometry=td.Box(center=core_center, size=(0, Dy_exp, Dz_exp)),
                dl=dl,
            )
        ]
    elif propagation_axis=='z':
        mesh_override = [
            td.MeshOverrideStructure(
                geometry=td.Box(center=core_center, size=(0, Dy_exp, Dz_exp)),
                dl=dl,
            )
        ]
    else:
        print(f"Warning! unrecognized `propagation_axis`: {propagation_axis}")
        mesh_override = []
    return mesh_override


def waveguide_simulation(
    wavelength            =     [1.55], # vacuum wavelength of modeled mode [μm]
    propagation_axis      =     'y', # waveguide propagation axis ∈ ('x','y','z')
    simulation_volume     =     (6,6,6), # (Dx,Dy,Dz) [μm]
    simulation_center     =     (0,0,0),
    grid_spec             =     None,
    boundary_spec         =     None,
    min_steps_per_wvl     =     20, # specifies auto-grid spec
    run_time              =     1e-12, # run time for FDTD sim object (not used)
    dl                    =     (10e-3,10e-3,10e-3), # [μm] (dx,dy,dz) grid spacing in override region
    core_expansion_factor =     1.2,
    symmetry              =     (0,0,0),
    **kwargs,
):
    # Use periodic boundary conditions unless otherwise specified
    if boundary_spec is None:
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.Periodic())

    propagation_axis_idx = AXIS_MAP[propagation_axis]

    # Generate structures (geometric objects with associated materials)
    structures = waveguide_structures(
        # wavelength      = wavelength,
        # length     =   simulation_volume[propagation_axis_idx]+10.0,
        **kwargs,
    )

    mesh_override = _core_mesh_override(
        structures,
        propagation_axis      =   propagation_axis, # waveguide propagation axis ∈ ('x','y','z')
        dl         =   dl, # [μm] (dx,dy,dz) grid spacing in override region
        core_expansion_factor = core_expansion_factor,
    )

    # Use automatic grid spec unless otherwise specified
    if grid_spec is None:   
        # If dl is none, no core mesh refinement
        grid_spec = td.GridSpec.auto(min_steps_per_wvl=min_steps_per_wvl, wavelength=min(wavelength), override_structures=mesh_override)

    # Create Tidy3D simulation object
    sim = td.Simulation(
        size=simulation_volume,
        center = simulation_center,
        grid_spec=grid_spec,
        structures=structures,
        run_time=run_time,
        boundary_spec=boundary_spec,
        symmetry = symmetry
    )
    return sim


def waveguide_modesolver(
    wavelength     =   [1.55], # vacuum wavelength of modeled mode [μm]
    simulation_volume   =   (6,6,6), # (Dx,Dy,Dz) [μm]
    simulation_center   =   (0,0,0),
    propagation_axis      =   'y', # waveguide propagation axis ∈ ('x','y','z')
    materials         =   DEFAULT_MATERIALS,
    mode_spec         =   DEFAULT_MODE_SPEC,
    # recalc_target_neff  = True,
    colocate: bool   =   False,
    direction         =   "+",
    **kwargs,
):
    # Define tidy3D.Simulation object
    sim = waveguide_simulation(
        wavelength     =   wavelength,
        materials         =   materials,
        simulation_volume   =   simulation_volume,
        simulation_center   =   simulation_center,
        **kwargs,
    )

    # Specify Cross-section Plane for Mode Solving
    if propagation_axis== "y":
        # cross_section_plane = td.Box(center=(0, 0, 0), size=(4, 0, 3.5))
        cross_section_plane = td.Box(center=simulation_center, size=(simulation_volume[0], 0, simulation_volume[2]))
    elif propagation_axis=="x":
        # cross_section_plane = td.Box(center=(0, 0, 0), size=(0, 4, 3.5))
        cross_section_plane = td.Box(center=simulation_center, size=(0,simulation_volume[1], simulation_volume[2]))

    frequency = td.C_0 / np.array(wavelength) # Optical frequency [Hz]

    mode_solver = ModeSolver(
        simulation=sim,
        plane=cross_section_plane,
        mode_spec=mode_spec,
        freqs=frequency,
        colocate=colocate,
        direction=direction,
    )

    return mode_solver


#%% Fast waveguide simulation setup using waveguide.RectangularDielectric()
# Note: waveguide.RectangularDielectric() doesn't have a built-in method for doing a core mesh override.  If need higher grid resolution, 
# change grid_resolution for entire simulation volume.  Alternatively, use the sin_clad_waveguide_modesolver() for more customization on 
# the core mesh refinement and inclusion of unetched slab 
# def rectDielectric(
#     core_width          =   2.0, # rib top width [μm]
#     core_thickness      =   0.75, # core layer thickness [μm]
#     sidewall_angle      =   0.0, # sidewall angle in [radian]
#             # 0<sidewall_angle<π/2 specifies a shrinking cross section along the `axis` direction,
#                     # and -π/2<sidewall_angle<0 specifies an expanding cross section along the `axis` direction.
#     length              =   1e30,   # length of straight waveguide section along ŷ [μm]
#     box_thickness       =   3.0,   # BOX thickness [μm]
#     slab_thickness      =   0.0,   #   substrate thickness [μm] (should extend beyond sim. boundary)
#     clad_thickness      =   3.0,
#     wavelength          =   1.55, # vacuum wavelength of modeled mode [μm]
#     normal_axis         =   'z', # epitaxial axis ∈ ('x','y','z')
#     propagation_axis    =   'y', # waveguide propagation axis ∈ ('x','y','z')
#     core_medium         =   'LT',
#     box_medium          =   'sio2',
#     clad_medium         =   'air',
#     materials           =   DEFAULT_MATERIALS, 
#     origin              =   (0,0,0), # base of waveguide along normal axis, center of waveguide along remaining axes
#     grid_resolution     =   30, # simulation grid resolution [μm]
#     mode_spec           =   td.ModeSpec(
#         num_modes = 3,
#         target_neff = 2.0, 
#         filter_pol = None,
#         num_pml = (0,0),
#         precision = 'double',
#         bend_radius = None,
#         bend_axis = None, 
#         group_index_step = 0.007)
#     ):
    
#     wg = waveguide.RectangularDielectric(
#         core_width = core_width,
#         core_thickness = core_thickness,
#         sidewall_angle = sidewall_angle,    
#         length = length,
#         box_thickness = box_thickness,
#         slab_thickness = slab_thickness,
#         clad_thickness = clad_thickness,
#         wavelength = wavelength,
#         normal_axis = AXIS_MAP[normal_axis],
#         propagation_axis = AXIS_MAP[propagation_axis],
#         core_medium = materials[core_medium],
#         box_medium = materials[box_medium],
#         clad_medium = materials[clad_medium],
#         origin = origin,
#         grid_resolution = grid_resolution,
#         mode_spec = mode_spec
#     )
    
#     return wg

# #%% Mode solve
# wavelength = np.linspace(0.80, 1.60, 10)
# wg = thick_sin_rectDielectric(wavelength=wavelength)

# wg.plot_structures(y=0)
# mode_data = wg.mode_solver.solve()

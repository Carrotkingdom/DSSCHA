# Import the sscha code
import sscha, sscha.Ensemble, sscha.SchaMinimizer, sscha.Relax, sscha.Utilities
from sscha.Dsscha import get_energy_force_stress, get_dpdata_labeled_sys

# Import the cellconstructor library to manage phonons
import cellconstructor as CC, cellconstructor.Phonons
import cellconstructor.Structure, cellconstructor.calculators

# Import the force field of Gold
import ase, ase.calculators
from ase.calculators.emt import EMT

# Import numerical and general pourpouse libraries
import numpy as np, matplotlib.pyplot as plt
import sys, os

import dpdata
from dpdata import System
from dpdata.data_type import Axis, DataError, DataType, get_data_types  

from typing import Tuple, Optional

from deepmd.calculator import DP

def get_box_vector(poscar_file):
    with open(poscar_file, 'r') as file:
        poscar_lines = file.readlines()

    # Extract lattice vectors
    lattice_vectors = []
    for i in range(2, 5):
        lattice_vectors.append([float(x) for x in poscar_lines[i].split()])

    return lattice_vectors

def _reciprocal_box(box) :
    rbox = np.linalg.inv(box)
    rbox = rbox.T
    return rbox

def make_qspacing_qpoints(box, qspacing) :
    if type(qspacing) is not list:
        qspacing = [qspacing, qspacing, qspacing]
    box = np.array(box)
    rbox = _reciprocal_box(box)
    qpoints = [max(1,(np.ceil(2 * np.pi * np.linalg.norm(ii) / ks).astype(int))) for ii,ks in zip(rbox,qspacing)]
    return qpoints


def gather_ensemble_confs(
    ss: dpdata.System,
    save_ensemble: Optional[str] = None,
) -> dpdata.System:
    """gather the sscha saved ensemble configurations into a dpdata.System.
    
    Parameters
    ----------
    ss  dpdata.System
        The input configuration (classical conf)
    save_ensemble       str
        The path saving the ensemble confs

    Returns
    -------
    data        dpdata.System
        The ensemble configurations

    """

    import glob
    from pathlib import Path
    if save_ensemble is None:
        return None
    ret_ss = ss.copy()

    file_names = glob.glob(str(Path(save_ensemble)/"xats_pop*.npy"))

    all_x = []
    for ii in file_names:
      all_x.append(np.load(ii))
    all_x = np.concatenate(all_x, axis=0)
    nframes = all_x.shape[0]    
    all_cells = np.tile(ret_ss["cells"], [nframes, 1, 1])

    ret_ss.data["coords"] = all_x
    ret_ss.data["cells"] = all_cells
    return ret_ss


def dsscha(
    data: dpdata.System,
    calculator: ase.calculators.calculator.Calculator,
    temperature: float,
    n_configs: int,
    supercell: Tuple[int] = (1,1,1),
    max_iterations: int = 200,
    min_iterations: int = 0,
    normalize_dyn: float = 0.001,
    use_symm: bool = True,
    infer_configs: Optional[int] = None,
    save_ensemble: Optional[str] = None,
    ignore_small_w: bool = True,
    ignore_small_w_threshold: float = 3e-9,
) -> dpdata.LabeledSystem:
    """Compute the sscha free energy and the corresponding forces and virial tensor.

    Parameters
    ----------
    data        dpdata.System
        the centroid configuration of the system, given by dpdata.System
    calculator  ase.calculators.calculator.Calculator
        the calculator that computes the classical energy, force and virial.
    temperature float
        the temperature
    n_configs   int
        number of configurations that sample the ion distribution.
    supercell   Tuple[int]
        the copy of the system to form a super cell
    max_iterations      int
        the maximum number of iterations
    min_iterations      int
        the minimum number of iterations
    normalize_dyn       float
        the constant used to normalize the dynamic matrix.
    use_symm     bool
        whether to use symmetries. (False not working at the moment)
    infer_configs       Optional[int]
        number of configurations used for the inference after training. 
        if set None, the same number as n_configs will be used.
    save_ensemble       Optional[str]
        save the ensemble used during training.
    ignore_small_w_threshold       float
        the phonon frequencies smaller than this value are ignored

    Returns
    -------
    labeled_data        dpdata.LabeledSystem
        the centroid configurations togather with the labels (free energy, force
        and the virial).

    """

    # generate structure
    ase_atoms = data.to("ase/structure")[0]
    my_structure = CC.Structure.Structure()
    my_structure.generate_from_ase_atoms(ase_atoms)

    # Compute the harmonic phonons
    # NOTE: if the code is run with mpirun, the calculation goes in parallel
    my_harmonic_dyn = CC.Phonons.compute_phonons_finite_displacements(
      my_structure, calculator, supercell = supercell, use_symmetries=use_symm)

    # Impose the symmetries
    if use_symm:
      my_harmonic_dyn.Symmetrize()

    # If the dynamical matrix has imaginary frequencies, remove them
    my_harmonic_dyn.ForcePositiveDefinite()    

    # normalize the dynamic matrix
    ndof = my_harmonic_dyn.dynmats[0].shape[-1]
    for ii in range(my_harmonic_dyn.nqirr):
      my_harmonic_dyn.dynmats[ii] += normalize_dyn * np.eye(ndof)

    # Initialize the random ionic ensemble
    ensemble = sscha.Ensemble.Ensemble(
        my_harmonic_dyn, 
        temperature, 
        ignore_small_w=ignore_small_w,
        epsilon_w=ignore_small_w_threshold,
    )

    # Initialize the free energy minimizer
    minim = sscha.SchaMinimizer.SSCHA_Minimizer(
      ensemble,
      minim_struct=False,
      meaningful_factor=0.2,
      neglect_symmetries=(not use_symm),
      # max_ka=max_iterations,
      # min_ka=min_iterations,
    )
    minim.set_minimization_step(0.01) 

    # Initialize the NVT simulation
    relax = sscha.Relax.SSCHA(
      minim,
      calculator,
      N_configs=n_configs,
      max_pop=max_iterations,
      min_pop=min_iterations,
      save_dyn=False,
      save_ensemble=save_ensemble is not None,
    )

    # Run the NVT simulation (save the stress to compute the pressure)
    _, all_sys = relax.relax(
        get_stress = True,
        ensemble_loc=save_ensemble,
        cal_dpdata=True,
    )
    
    # Now we can save the final dynamical matrix
    relax.minim.finalize()

    # make inference ensemble if infer_configs != n_configs
    if infer_configs is not None and infer_configs != n_configs:
      extra_ensemble = sscha.Ensemble.Ensemble(
          relax.minim.dyn, 
          temperature,
          ignore_small_w=ignore_small_w,
          epsilon_w=ignore_small_w_threshold,
      )    
      extra_ensemble.generate(N=infer_configs)
      extra_ensemble.compute_ensemble(calculator)
    else:
      extra_ensemble = None

    # convert to dpdata.LabeledSystem
    ss = get_dpdata_labeled_sys(relax.minim, extra_ensemble=extra_ensemble)

    return ss, all_sys



def main():
    import argparse
    parser = argparse.ArgumentParser(
      description='dsscha computation'
    )
    parser.add_argument('INPUT', type=str, help="input folder in deepmd/npy format")
    parser.add_argument('OUTPUT', type=str, help="output folder in deepmd/npy format")
    parser.add_argument('-d', '--dp', type=str, default='model.ckpt.pt', help="the name of the dp model")
    parser.add_argument('-f', '--frame', type=int, default=0, help="the frame index of the input")
    parser.add_argument('-t', '--temperature', type=float, default=300., help="the temperature")
    parser.add_argument('-n', '--n_configs', type=int, default=512, help="the number of training configurations")
    parser.add_argument('-i', '--infer_configs', type=int, help="the number of inference configurations, default is the number of training configurations")
    parser.add_argument('-m', '--max_iterations', type=int, default=512, help="the maximal number of iterations")
    parser.add_argument('--min_iterations', type=int, default=0, help="the minimal number of iterations")
    parser.add_argument('--normalize_dyn', type=float, default=1e-3, help="normalization const for the dynamical matrix")
    parser.add_argument('-s', '--save_ensemble', type=str, help="the ensemble used during training")
    parser.add_argument('--n_super_cell', type=int, default=1, help="number of super cells on each direction")
    parser.add_argument('--q_spacing', type=float, default=0.10, help="spacing of q-grids in the reciprocal lattice")
    parser.add_argument('--no_ignore_small_w', action="store_true", help="do not eliminate small imaginary frequency.")
    parser.add_argument('--ignore_small_w_threshold', type=float, default=3e-9, help="phonone freqencies amller than this value are ignored.")
    args = parser.parse_args()

    # supercell=(4,4,4)
    System('deepmd/','deepmd/npy').to_vasp_poscar('POSCAR')
    qpt=make_qspacing_qpoints(get_box_vector('POSCAR'),args.q_spacing)

    #supercell=(args.n_super_cell, args.n_super_cell, args.n_super_cell)
    supercell=(qpt[0],qpt[1],qpt[2])
    print('Generated',supercell,'q-grids')

    ignore_small_w = not args.no_ignore_small_w

    ss_input = dpdata.System(args.INPUT, 'deepmd/npy')[args.frame]

    if args.infer_configs is None:
      args.infer_configs = args.n_configs

    print("arguments")
    print(args)

    ss, all_sys = dsscha(
      ss_input,
      DP(model=args.dp),
      args.temperature,
      args.n_configs,
      supercell=supercell,
      max_iterations=args.max_iterations,
      min_iterations=args.min_iterations,
      normalize_dyn=args.normalize_dyn,
      infer_configs=args.infer_configs,
      save_ensemble=args.save_ensemble,
      ignore_small_w=ignore_small_w,
      ignore_small_w_threshold=args.ignore_small_w_threshold,
    )

    ss.to("deepmd/npy", args.OUTPUT)
    all_sys.to("deepmd/npy", args.OUTPUT+".all")

    if args.save_ensemble is not None:
        confs = gather_ensemble_confs(ss_input, args.save_ensemble)
        confs.to("deepmd/npy", args.save_ensemble)


if __name__ == "__main__":
    main()

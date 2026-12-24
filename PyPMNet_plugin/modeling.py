import argparse
from pathlib import Path
import logging
import os
import sys
from utils.parse_rcsb_pdb import download_pdb, parse_pdb
from utils import visualize
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__))) #plugin_test
import openmp_macos
from src import pmnet
from src.pmnet.module import PharmacoNet
from src.pmnet import PharmacophoreModel


SUCCESS = 0
EXIT = 1
FAIL = 2


class Modeling_ArgParser(argparse.ArgumentParser):
    def __init__(self):
        super().__init__("pharmacophore modeling script")
        self.formatter_class = argparse.ArgumentDefaultsHelpFormatter

        # config
        cfg_args = self.add_argument_group("config")
        cfg_args.add_argument("--pdb", type=str, help="RCSB PDB code")
        cfg_args.add_argument("-l", "--ligand_id", type=str, help="RCSB ligand code")
        cfg_args.add_argument(
            "-p", "--protein", type=str, help="custom path of protein pdb file (.pdb)"
        )
        cfg_args.add_argument("-c", "--chain", type=str, help="Chain")
        cfg_args.add_argument(
            "-a", "--all", action="store_true", help="use all binding sites"
        )
        cfg_args.add_argument(
            "--out_dir",
            type=str,
            help="custom directorh path. default: '<plugin_root>/result/{PDBID or prefix}'",
        )
        cfg_args.add_argument("--prefix", type=str, help="task name. default: {PDBID}")
        cfg_args.add_argument(
            "--suffix",
            choices=("pm", "json"),
            type=str,
            help="extension of pharmacophore model (pm (default) | json)",
            default="pm",
        )

        # system config
        env_args = self.add_argument_group("environment")
        env_args.add_argument(
            "--weight_path", type=str, help="(Optional) custom pharmaconet weight path"
        )
        env_args.add_argument(
            "--cuda", action="store_true", help="use gpu acceleration with CUDA"
        )
        env_args.add_argument(
            "--force", action="store_true", help="force to save the pharmacophore model"
        )
        env_args.add_argument("-v", "--verbose", action="store_true", help="verbose")

        # config
        adv_args = self.add_argument_group("Advanced Setting")
        adv_args.add_argument(
            "--ref_ligand",
            type=str,
            help="path of ligand to define the center of box (.sdf, .pdb, .mol2)",
        )
        adv_args.add_argument(
            "--center", nargs="+", type=float, help="coordinate of the center"
        )


def main(args):
    logging.info(pmnet.__description__)
    assert (
        args.prefix is not None or args.pdb is not None
    ), "MISSING PREFIX: `--prefix` or `--pdb`"
    PREFIX = args.prefix if args.prefix else args.pdb

    # NOTE: Setting
    if args.out_dir is None:
        PLUGIN_DIR = Path(os.path.abspath(os.path.dirname(__file__)))
        SAVE_DIR = PLUGIN_DIR / "Results" / PREFIX
    else:
        SAVE_DIR = Path(args.out_dir)
    SAVE_DIR.mkdir(exist_ok=True, parents=True)

    # NOTE: Load PharmacoNet
    module = PharmacoNet("cuda" if args.cuda else "cpu", weight_path=args.weight_path)
    logging.info("Load PharmacoNet finish")

    # NOTE: Set Protein
    protein_path: str
    if isinstance(args.pdb, str):
        protein_path = str(SAVE_DIR / f"{PREFIX}.pdb")
        if not os.path.exists(protein_path):
            logging.info(f"Download {args.pdb} to {protein_path}")
            download_pdb(args.pdb, protein_path)
        else:
            logging.info(f"Load {protein_path}")
    elif isinstance(args.protein, str):
        protein_path = args.protein
        assert os.path.exists(protein_path)
        logging.info(f"Load {protein_path}")
    else:
        raise Exception("Missing protein: `--pdb` or `--protein`")

    # NOTE(plugin): hotspot editing (skip / move / re-radius) is a GUI-only feature, so
    # only `run_pharmacophore_model` sets these on `args`; `Modeling_ArgParser` does not
    # define them. Resolved once here with getattr so the command line keeps working:
    # absent -> None -> plain upstream behaviour.
    skip_indices = getattr(args, "skip_indices", None)
    position_overrides = getattr(args, "hotspot_position_overrides", None)
    radius_overrides = getattr(args, "hotspot_radius_overrides", None)

    # NOTE: Functions
    def run_pmnet(filename, ligand_path=None, center=None) -> PharmacophoreModel:

        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        model_path = SAVE_DIR / f"{filename}.{args.suffix}"
        pymol_path = SAVE_DIR / f"{filename}_pymol.pse"

        pymol_path = SAVE_DIR / f"{filename}_pymol.pse"
        if (not args.force) and os.path.exists(model_path):
            logging.warning(f"Modeling Pass - {model_path} exists")
            pharmacophore_model = PharmacophoreModel.load(str(model_path))
        else:
            # macOS: torch is pinned to 1 thread everywhere else (see plugin.py and
            # openmp_macos.py). The CNN inference is ~95% of this call and runs alone,
            # so it is the one place worth giving every core -- but only when dyld
            # reports a single OpenMP runtime in this process; otherwise 1 thread as before.
            with openmp_macos.modeling_threads() as _threads:
                if _threads:
                    logging.info(f"Running inference on {_threads} thread(s)")
                pharmacophore_model = module.run(
                    protein_path, ref_ligand_path=ligand_path, center=center,
                    skip_indices=skip_indices,
                    hotspot_position_overrides=position_overrides,
                    hotspot_radius_overrides=radius_overrides,
                )
            pharmacophore_model.save(str(model_path))
            

            # state = pharmacophore_model.__getstate__()
            # import json
            # # Convertilo in stringa JSON leggibile
            # state_str = json.dumps(state, indent=2)
            # # Logga lo stato
            # logging.info("PHARMACOPHORE MODEL STATE:\n%s", state_str)
            
            # import inspect

            # file_path = inspect.getfile(PharmacophoreModel)
            # abs_path = os.path.abspath(file_path)
            # logging.info(f"PharmacophoreModel loaded from: {abs_path}")


            logging.info(f"Save Pharmacophore Model to {model_path}")
        if (not args.force) and os.path.exists(pymol_path):
            logging.warning(f"Visualizing Pass - {pymol_path} exists\n")
        else:
            visualize.visualize_single(
                pharmacophore_model, protein_path, ligand_path, PREFIX, str(pymol_path),
                # NOTE(plugin): site view radius from the GUI; the CLI keeps the default.
                site_radius=getattr(args, "site_radius", visualize.SITE_RADIUS_DEFAULT),
            )
            logging.info(f"Save Pymol Visualization Session to {pymol_path}\n")
        return pharmacophore_model

    def run_pmnet_ref_ligand(ligand_path) -> PharmacophoreModel:
        logging.info(f"Using center of {ligand_path} as center of box")
        # return run_pmnet(f"{PREFIX}_{Path(ligand_path).stem}_model", ligand_path)
        return run_pmnet(f"{PREFIX}_model", ligand_path)

    def run_pmnet_center(center) -> PharmacophoreModel:
        x, y, z = center
        logging.info(f"Using center {(x, y, z)}")
        # Uniform filename ({PREFIX}_model) like the ref-ligand path, so the GUI's
        # naming convention works for centerless (apo) modeling too. Only one
        # center is ever modeled per invocation, so no disambiguation is needed.
        return run_pmnet(f"{PREFIX}_model", center=(x, y, z))

    def run_pmnet_inform(inform) -> PharmacophoreModel:
        logging.info(f"Running {inform.order}th Ligand...\n{str(inform)}")
        return run_pmnet(
            f"{PREFIX}_{inform.pdbchain}_{inform.id}_model",
            inform.file_path,
            inform.center,
        )

    def run_pmnet_manual_center():
        logging.info("Enter the center of binding site manually:")
        x = float(input("x: "))
        y = float(input("y: "))
        z = float(input("z: "))
        return run_pmnet_center((x, y, z))

    ############
    # NOTE: Run!!

    # NOTE: Case 1 With Custom Autobox Ligand Center
    if args.ref_ligand is not None:
        assert os.path.exists(
            args.ref_ligand
        ), f"Wrong Path!. The arguments for reference ligand does not exist ({args.ref_ligand})"
        # NOTE: returns the model (not the status code): this is the value
        # expected by run_pharmacophore_model(). The CLI __main__ ignores the
        # return value, so nothing changes for command-line use.
        return run_pmnet_ref_ligand(args.ref_ligand)

    # NOTE: Case 2: With Custom Center
    if args.center is not None:
        assert (
            len(args.center) == 3
        ), "Wrong Center!. The arguments for center coordinates should be 3. (ex. --center 1.00 2.00 -1.50)"
        return run_pmnet_center(args.center)

    # NOTE: Case 3: With Detected Ligand(s) Center
    # NOTE: Ligand Detection
    inform_list = parse_pdb(PREFIX, protein_path, SAVE_DIR)

    # NOTE: Case 3-1: No detected Ligand
    if len(inform_list) == 0:
        logging.warning("No ligand is detected!")
        run_pmnet_manual_center()
        return SUCCESS

    # NOTE: Case 3-2: with `all` option
    if args.all:
        logging.info(f"Use All Binding Site (-a | --all)")
        model_dict = {}
        for inform in inform_list:
            model_dict[f"{PREFIX}_{inform.pdbchain}_{inform.id}"] = (
                run_pmnet_inform(inform),
                inform.file_path,
            )
        pymol_path = SAVE_DIR / f"{PREFIX}.pse"
        logging.info(f"Visualize all pharmacophore models...")
        if (not args.force) and os.path.exists(pymol_path):
            logging.warning(f"Visualizing Pass - {pymol_path} exists\n")
        else:
            visualize.visualize_multiple(
                model_dict, protein_path, PREFIX, str(pymol_path)
            )
            logging.info(f"Save Pymol Visualization Session to {pymol_path}\n")
        return

    inform_list_text = "\n\n".join(str(inform) for inform in inform_list)
    logging.info(
        f"A total of {len(inform_list)} ligand(s) are detected!\n{inform_list_text}\n"
    )

    # NOTE: Case 3-3: pattern matching
    if args.ligand_id is not None or args.chain is not None:
        logging.info(
            f"Filtering with matching pattern - ligand id: {args.ligand_id}, chain: {args.chain}"
        )
        filtered_inform_list = []
        for inform in inform_list:
            if args.ligand_id is not None and args.ligand_id.upper() != inform.id:
                continue
            if args.chain is not None and args.chain.upper() not in [
                inform.pdbchain,
                inform.authchain,
            ]:
                continue
            filtered_inform_list.append(inform)
        inform_list = filtered_inform_list
        del filtered_inform_list

        if len(inform_list) == 0:
            logging.warning(f"No matching pattern!")
            return FAIL
        if len(inform_list) > 1:
            inform_list_text = "\n\n".join(str(inform) for inform in inform_list)
            logging.info(
                f"A total of {len(inform_list)} ligands are selected!\n{inform_list_text}\n"
            )

    if len(inform_list) == 1:
        run_pmnet_inform(inform_list[0])
        return SUCCESS

    logging.info(
        f"Select the ligand number(s) (ex. {inform_list[-1].order} ; {inform_list[0].order},{inform_list[-1].order} ; manual ; all ; exit)"
    )
    inform_dic = {str(inform.order): inform for inform in inform_list}
    answer = ask_prompt(inform_dic)
    if answer == "exit":
        return EXIT
    if answer == "manual":
        run_pmnet_manual_center()
        return SUCCESS
    if answer == "all":
        filtered_inform_list = inform_list
    else:
        number_list = answer.split(",")
        filtered_inform_list = []
        for number in number_list:
            filtered_inform_list.append(inform_dic[number.strip()])
    for inform in filtered_inform_list:
        run_pmnet_inform(inform)
    return SUCCESS


def ask_prompt(number_dic):
    flag = False
    while not flag:
        answer = input("ligand number: ")
        if answer in ["all", "exit", "manual"]:
            break
        number_list = answer.split(",")
        for number in number_list:
            if number.strip() not in number_dic:
                flag = False
                logging.warning(f"Invalid number: {number}")
                break
            else:
                flag = True
    return answer


if __name__ == "__main__":
    parser = Modeling_ArgParser()
    args = parser.parse_args()
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
    main(args)


def run_pharmacophore_model(
    protein_path: str,
    ligand_path: str | None,
    prefix: str,
    suffix: str = "json",
    out_dir: str | None = None,
    weight_path: str | None = None,
    use_cuda: bool = False,
    force: bool = False,
    verbose: bool = False,
    skip_indices=None,
    hotspot_position_overrides: dict[int, tuple[float, float, float]] | None = None,  # <—
    hotspot_radius_overrides: dict[int, float] | None = None, # <—
    center: tuple[float, float, float] | None = None,  # box center when no ligand (apo)
    site_radius: float = visualize.SITE_RADIUS_DEFAULT,  # radius (A) of the site view in the .pse
    ) -> PharmacophoreModel:

    class Args:
        pass
    args = Args()
    args.protein = protein_path
    args.ref_ligand = ligand_path
    args.prefix = prefix
    args.suffix = suffix
    args.out_dir = out_dir
    args.weight_path = weight_path
    args.cuda = use_cuda
    args.force = force
    args.verbose = verbose
    args.skip_indices = skip_indices
    args.hotspot_position_overrides = hotspot_position_overrides  # <—
    args.hotspot_radius_overrides = hotspot_radius_overrides  # <—

    args.pdb = None
    args.ligand_id = None
    args.chain = None
    args.all = False
    # When no ligand is given, fall back to the explicit center (apo proteins).
    args.center = center
    args.site_radius = site_radius
    

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    return _run_pmnet_script(args)

def _run_pmnet_script(args) -> PharmacophoreModel:
    # This is the same logic from `main()` in modeling.py, but adapted to receive `args` directly.
    # Return the pharmacophore model from `run_pmnet_*` instead of exiting with SUCCESS code.
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)

    return main(args)  # return result from main



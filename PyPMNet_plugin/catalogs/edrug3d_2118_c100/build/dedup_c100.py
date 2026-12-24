"""Remove near-duplicate records from a catalogue's molecules/ folder, in place.

Within each file (records in order of increasing energy, as written by confgen100.py) a
record is kept only if its heavy-atom RMSD (optimal superposition, graph symmetry taken into
account, same code as confgen100.py) to every record kept before it is >= 0.25 A; each
group of near-duplicates is thus represented by its lowest-energy member. Kept records are
copied verbatim except for `conformer_rank` and `_pypmnet_record`, renumbered 1..n.

usage: python dedup_c100.py MOLECULES_DIR [--pairs near_duplicate_pairs.csv] [--write]
Without --write it only reports what it would remove.
"""
import sys, os, re, glob, csv, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import confgen100 as c

THRESH = 0.25
HDR = re.compile(r"(>  <[^>\n]+>  \()\d+(\))")


def kept_records(path):
    recs = list(Chem.SDMolSupplier(path, removeHs=False))
    if any(r is None for r in recs):
        raise ValueError(f"{path}: unreadable record")
    mol = Chem.Mol(recs[0]); mol.RemoveAllConformers()
    for r in recs:
        mol.AddConformer(Chem.Conformer(r.GetConformer()), assignId=True)
    E = [float(r.GetProp("dE_kcal_mol")) for r in recs]
    if any(b < a - 1e-9 for a, b in zip(E, E[1:])):
        raise ValueError(f"{path}: records not in energy order")
    atoms, perms = c.symmetry_perms(mol, {})
    X = np.array([cf.GetPositions()[atoms] for cf in mol.GetConformers()])
    R = c.rmsd_matrix(X, perms)
    keep = []
    for i in range(len(recs)):
        if not keep or R[i, keep].min() >= THRESH:
            keep.append(i)
    return os.path.basename(path), len(recs), keep


def rewrite(path, keep):
    text = open(path, encoding="utf-8").read()
    blocks = text.split("$$$$\n")
    if blocks[-1].strip():
        raise ValueError(f"{path}: does not end with a record terminator")
    blocks = blocks[:-1]
    out = []
    for new_k, i in enumerate(keep, start=1):
        b = HDR.sub(lambda m: f"{m.group(1)}{new_k}{m.group(2)}", blocks[i])
        for tag in ("conformer_rank", "_pypmnet_record"):
            b, n = re.subn(rf"(>  <{tag}>  \(\d+\) ?\n)\d+", lambda m: m.group(1) + str(new_k), b)
            if n != 1:
                raise ValueError(f"{path}: tag {tag} found {n} times in record {i + 1}")
        out.append(b + "$$$$\n")
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(out))
    os.replace(tmp, path)


def check(path, keep, ref_xyz):
    recs = list(Chem.SDMolSupplier(path, removeHs=False))
    assert len(recs) == len(keep), path
    for k, r in enumerate(recs, start=1):
        assert int(r.GetProp("conformer_rank")) == k, path
        assert np.allclose(r.GetConformer().GetPositions(), ref_xyz[k - 1], atol=1e-4), path


def work(args):
    path, write = args
    name, n, keep = kept_records(path)
    if write and len(keep) < n:
        ref = [m.GetConformer().GetPositions() for m in Chem.SDMolSupplier(path, removeHs=False)]
        rewrite(path, keep)
        check(path, keep, [ref[i] for i in keep])
    return name, n, keep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("molecules")
    ap.add_argument("--pairs")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--workers", type=int, default=22)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.molecules, "*.sdf")))
    with Pool(a.workers) as p:
        res = p.map(work, [(f, a.write) for f in files], chunksize=8)
    removed = {(name[:-4], i + 1) for name, n, keep in res for i in set(range(n)) - set(keep)}
    n_in = sum(n for _, n, _ in res)
    n_out = sum(len(k) for _, _, k in res)
    print(f"files {len(res)}; records {n_in} -> {n_out} (removed {n_in - n_out}); "
          f"molecules changed: {sum(1 for _, n, k in res if len(k) < n)}; "
          f"conformers per molecule min/median/max: {min(len(k) for *_, k in res)}/"
          f"{int(np.median([len(k) for *_, k in res]))}/{max(len(k) for *_, k in res)}")
    if a.pairs:
        with open(a.pairs) as fh:
            listed = {(r["molecule"], int(r["record"])) for r in csv.DictReader(fh)}
        print("matches the near-duplicate table:", listed == removed,
              f"(table {len(listed)}, computed {len(removed)})")
    print("written" if a.write else "dry run: nothing written")

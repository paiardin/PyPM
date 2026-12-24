import sys, glob, os
sys.argv = ['x']; sys.path.insert(0, '.')
import confgen100 as c, numpy as np
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign
RDLogger.DisableLog("rdApp.*")
C = '/home/alessandro/.pymol/startup/PyPMNet_plugin/catalogs/edrug3d_2118_c100/molecules/'

def analyse(path):
    recs = list(Chem.SDMolSupplier(path, removeHs=False))
    mol = Chem.Mol(recs[0]); mol.RemoveAllConformers()
    for r in recs:
        mol.AddConformer(Chem.Conformer(r.GetConformer()), assignId=True)
    atoms, perms = c.symmetry_perms(mol, {})
    X = np.array([cf.GetPositions()[atoms] for cf in mol.GetConformers()])
    R = c.rmsd_matrix(X, perms)
    E = np.array([float(r.GetProp('dE_kcal_mol')) for r in recs])
    reps, out = [], []
    for i in range(len(recs)):
        if not reps or R[i, reps].min() >= 0.25:
            reps.append(i); continue
        j = reps[int(np.argmin(R[i, reps]))]
        out.append((os.path.basename(path)[:-4], i, j, float(R[i, j]), float(E[i] - E[j])))
    return out

def moving_atoms(name, i, j):
    """Superpose record i on j using the heavy atoms (identity map), then report the atoms
    that move most: hydrogens labelled by the heavy atom they sit on."""
    recs = list(Chem.SDMolSupplier(C + name + '.sdf', removeHs=False))
    a, b = Chem.Mol(recs[i]), recs[j]
    heavy = [x.GetIdx() for x in a.GetAtoms() if x.GetAtomicNum() > 1]
    rdMolAlign.AlignMol(a, b, atomMap=[(k, k) for k in heavy])
    d = np.linalg.norm(a.GetConformer().GetPositions() - b.GetConformer().GetPositions(), axis=1)
    lab = []
    for k in np.argsort(-d)[:6]:
        at = a.GetAtomWithIdx(int(k))
        host = at.GetNeighbors()[0].GetSymbol() if at.GetAtomicNum() == 1 and at.GetDegree() else ''
        lab.append(f"{at.GetSymbol()}{'(on ' + host + ')' if host else ''} {d[k]:.2f}")
    return lab, float(np.sqrt((d[heavy] ** 2).mean()))

if __name__ == '__main__':
    with Pool(22) as p:
        res = [q for r in p.map(analyse, sorted(glob.glob(C + '*.sdf')), chunksize=8) for q in r]
    rm = np.array([r[3] for r in res]); dE = np.abs(np.array([r[4] for r in res]))
    n = len(res)
    A = (rm < 0.01) & (dE < 0.01)
    B = (rm < 0.05) & ~A
    Cc = rm >= 0.05
    print(f"near-duplicate records: {n}")
    print(f"A identical minimum (RMSD<0.01 A and |dE|<0.01 kcal/mol): {A.sum()} ({A.mean():.1%})")
    print(f"B same skeleton (RMSD<0.05 A) but different energy:       {B.sum()} ({B.mean():.1%}); |dE| p50/p90/max {np.round(np.percentile(dE[B],[50,90,100]),2).tolist()}")
    print(f"C close but distinct minima (0.05-0.25 A):               {Cc.sum()} ({Cc.mean():.1%}); |dE| p50/p90/max {np.round(np.percentile(dE[Cc],[50,90,100]),2).tolist()}")
    # which molecules carry category B with large dE
    big = sorted([r for r, b in zip(res, B) if b], key=lambda r: -abs(r[4]))
    seen, ex = set(), []
    for r in big:
        if r[0] not in seen:
            seen.add(r[0]); ex.append(r)
        if len(ex) == 4: break
    for name, i, j, rr, de in ex:
        lab, hr = moving_atoms(name, i, j)
        print(f"{name}: record {i+1} vs {j+1}: heavy RMSD {rr:.3f} A, dE {de:.2f} kcal/mol; most displaced atoms (A): {lab}")
    with open('near_duplicate_pairs.csv', 'w') as fh:
        fh.write('molecule,record,twin_record,heavy_rmsd_A,dE_vs_twin_kcal_mol,category\n')
        for r, a_, b_ in zip(res, A, B):
            fh.write(f"{r[0]},{r[1]+1},{r[2]+1},{r[3]:.5f},{r[4]:.4f},{'A' if a_ else ('B' if b_ else 'C')}\n")

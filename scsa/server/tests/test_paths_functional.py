# Functional test of scsa_paths on Windows: map D:\scsa_work to a scratch mirror and exercise the patched calls.
import scsa_paths, os, glob, json, sys, subprocess
print("installed:", scsa_paths.install(force=True))
R = r"D:\scsa_work\runs"
print("open raw     :", json.load(open(r"D:\scsa_work\runs\ext\marker.json")))
print("open fstring :", json.load(open(f"{R}\\ext\\marker.json")))
print("join         :", os.path.join(R, "ext", "marker.json"), os.path.exists(os.path.join(R, "ext", "marker.json")))
print("glob concat  :", [os.path.basename(p) for p in glob.glob(R + r"\reader_*.json")])
print("glob join    :", [os.path.basename(p) for p in glob.glob(os.path.join(R, "lhd", "a_s*.txt"))])
print("exists miss  :", os.path.exists(r"D:\scsa_work\runs\ext\claims_table.json"))
os.makedirs(r"D:\scsa_work\runs\new_dir", exist_ok=True); print("makedirs     :", os.path.isdir("D:/scsa_pathtest/runs/new_dir"))
with open(r"D:\scsa_work\runs\new_dir\w.txt", "w") as f: f.write("hi")
print("write        :", open("D:/scsa_pathtest/runs/new_dir/w.txt").read())
import numpy as np, torch, pickle
np.save(r"D:\scsa_work\runs\new_dir\a.npy", np.arange(3)); print("np           :", np.load(f"{R}\\new_dir\\a.npy"))
torch.save({"a": 1}, r"D:\scsa_work\runs\new_dir\t.pt"); print("torch        :", torch.load(os.path.join(R, "new_dir", "t.pt"), weights_only=False))
pickle.dump([1, 2], open(f"{R}\\new_dir\\p.pkl", "wb")); print("pickle       :", pickle.load(open(os.path.join(R, "new_dir", "p.pkl"), "rb")))
fd = os.open("D:/scsa_pathtest/runs/new_dir/w.txt", os.O_RDONLY); print("fd open ok   :", open(fd).read())
out = subprocess.run([r"C:\Users\user\.conda\envs\kcirec\python.exe", "-c", "import os;print(os.getcwd())"], cwd=r"C:\Users\user\scsa", capture_output=True, text=True)
print("subprocess   :", out.stdout.strip(), out.returncode)
os.replace(r"D:\scsa_work\runs\new_dir\w.txt", r"D:\scsa_work\runs\new_dir\w2.txt"); print("replace      :", os.path.exists(f"{R}\\new_dir\\w2.txt"))
print("basename     :", os.path.basename(r"D:\scsa_work\runs\lhd\featsU_test_s42.pkl"))
print("prompt safe  :", repr(scsa_paths.translate("Question: x\n Knowledge Triplets: y")))

# V1: cross-variant core analyses. Idempotent: every step skips when its output exists.
# U/L/B: p1..p5 + p3b on GTSQA seeds 42-44. R/K25/K50/K100: p2 and p5 only, seed 42.
# L seed 42 uses the retrained checkpoint (lhdL_s42.pt) and its selection sel_lhdLretr_s42.pkl.
$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$L = "D:\scsa_work\runs\lhd"; $R = "D:\scsa_work\runs"; $X = "$R\ext"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"; $env:KMP_DUPLICATE_LIB_OK = "TRUE"
New-Item -ItemType Directory -Force $X | Out-Null

function FeatsPath($tag, $sd) {
  if ($tag -eq "B") { if ($sd -eq 42) { return "$R\lhd_feats_test_s42.pkl" } else { return "$L\feats_test_s$sd.pkl" } }
  if ($tag -eq "R") { return "$L\featsR_test_s$sd.pkl" }
  return "$L\featsU_test_s$sd.pkl"
}
function CkptName($tag, $sd) {
  switch ($tag) {
    "U" { return "lhdU_s$sd.pt" } "L" { return "lhdL_s$sd.pt" } "B" { return "lhdB_s$sd.pt" }
    "R" { return "lhdR_s$sd.pt" } "K25" { return "lhdK25_s$sd.pt" } "K50" { return "lhdK50_s$sd.pt" } "K100" { return "lhdK100_s$sd.pt" }
  }
}

# backfill: U seed 42 core outputs already exist under the old names
$legacy = @{ "p1_proxy_s42.json" = "p1_lhdU_s42.json"; "p2_submodular_s42.json" = "p2_lhdU_s42.json"; "p3_mech_s42.json" = "p3_lhdU_s42.json";
             "p3b_fixed_s42.json" = "p3b_lhdU_s42.json"; "p4_sweep_s42.json" = "p4_lhdU_s42.json"; "p5_decomp_s42.json" = "p5_lhdU_s42.json" }
foreach ($k in $legacy.Keys) { if ((Test-Path "$X\$k") -and -not (Test-Path "$X\$($legacy[$k])")) { Copy-Item "$X\$k" "$X\$($legacy[$k])" } }

$full = @("U", "L", "B"); $lite = @("R", "K25", "K50", "K100")
foreach ($tag in ($full + $lite)) {
  foreach ($sd in @(42, 43, 44)) {
    if (($tag -in $lite) -and ($sd -ne 42)) { continue }
    $fp = FeatsPath $tag $sd; $cname = CkptName $tag $sd; $cp = "$L\$cname"
    if (-not (Test-Path $cp)) { "[skip] $tag s$sd ckpt missing"; continue }
    $scores = "$R\scores_full_gte_test_s$sd.pkl"
    $sel = "$L\sel_lhd${tag}_s$sd.pkl"
    if ($tag -eq "L" -and $sd -eq 42) { $sel = "$L\sel_lhdLretr_s42.pkl" }
    $common = @("--feats", $fp, "--scores", $scores, "--ckpt", $cp)
    "##### $tag s$sd #####"
    $o = "$X\p1_lhd${tag}_s$sd.json"
    if (-not (Test-Path $o)) {
      if (($tag -in $full) -and (Test-Path $sel)) {
        & $py p1_proxy.py @common --sel $sel --ref "$R\final2_s${sd}_sel.pkl" --ref-vhd "$R\sel_vhd_s$sd.pkl" --out $o | Select-String "violations|F=|saved"
      } else { "[skip] p1 $tag s$sd (no sel)" }
    }
    foreach ($job in @(@("p2_submodular.py", "p2"), @("p5_decomp.py", "p5"), @("p3_mech.py", "p3"), @("p3b_fixed.py", "p3b"), @("p4_sweep.py", "p4"))) {
      $script = $job[0]; $p = $job[1]
      if (($p -in @("p3", "p3b", "p4")) -and ($tag -in $lite)) { continue }
      $o = "$X\${p}_lhd${tag}_s$sd.json"
      if (Test-Path $o) { continue }
      & $py $script @common --out $o | Select-String "K=|saved|equiv|bucket"
    }
  }
}
"##### V1 DONE #####"

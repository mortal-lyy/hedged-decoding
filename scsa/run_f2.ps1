$py = "C:\Users\user\.conda\envs\kcirec\python.exe"
$P = "D:\scsa_work\data\proc"; $R = "D:\scsa_work\runs"; $L = "$R\lhd"
Set-Location "C:\Users\user\scsa"
$env:PYTHONUTF8 = "1"
$te = "$L\featsU_test_s42.pkl"; $fixed = "$L\fixed_cfg_s42.json"
foreach ($name in @("f_eps0", "f_eps003", "f_eps03", "f_label", "f_triple", "f_notemp", "f_n1400", "f_n4200")) {
  "=== $name ==="
  & $py lhd_train.py select --feats $te --pkl "$P\test.pkl" --scores "$R\scores_full_gte_test_s42.pkl" --ckpt "$L\${name}_s42.pt" --out "$L\sel_${name}_s42.pkl" --ref-sel "$R\final2_s42_sel.pkl" --ref-vhd "$R\sel_vhd_s42.pkl" --fixed-cfg $fixed --metrics "$L\metrics_${name}_s42.json" 2>&1 | Select-String "^K= *50 ALL|Error|error"
}
"##### F2 DONE #####"

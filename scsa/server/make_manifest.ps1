# Build the transfer manifest for the server: every file to copy, its size and SHA-256.
# Output: D:\scsa_work\server_transfer\manifest.tsv  (relative path <TAB> bytes <TAB> sha256)
#         D:\scsa_work\server_transfer\summary.txt
# The manifest paths are relative to two roots: "scsa_work/..." (from D:\scsa_work) and "scsa/..." (from C:\Users\user\scsa).
# Nothing is copied or modified; this only reads.
param([switch]$NoHash)
$out = "D:\scsa_work\server_transfer"; New-Item -ItemType Directory -Force $out | Out-Null
$sets = @(
  @{ tag = "code";        root = "C:\Users\user\scsa";             prefix = "scsa";                      exclude = '\\__pycache__\\|\.pyc$' },
  @{ tag = "proc";        root = "D:\scsa_work\data\proc";        prefix = "scsa_work/data/proc";       exclude = '\.tmp$|dummy_' },
  @{ tag = "emb_gte";     root = "D:\scsa_work\data\emb_gte";     prefix = "scsa_work/data/emb_gte";    exclude = '^$' },
  @{ tag = "emb_bge";     root = "D:\scsa_work\data\emb";         prefix = "scsa_work/data/emb";        exclude = '^$' },
  @{ tag = "raw_gtsqa";   root = "D:\scsa_work\data\GTSQA";       prefix = "scsa_work/data/GTSQA";      exclude = '\\\.cache\\' },
  @{ tag = "raw_cwq";     root = "D:\scsa_work\data\cwq";         prefix = "scsa_work/data/cwq";        exclude = '\\\.cache\\' },
  @{ tag = "raw_webqsp";  root = "D:\scsa_work\data\webqsp";      prefix = "scsa_work/data/webqsp";     exclude = '\\\.cache\\' },
  @{ tag = "kg_raw";      root = "D:\scsa_work\data\ogbl_wikikg2_raw"; prefix = "scsa_work/data/ogbl_wikikg2_raw"; exclude = '\.log$' },
  @{ tag = "encoders";    root = "D:\scsa_work\models";           prefix = "scsa_work/models";          exclude = '^$' },
  @{ tag = "repos";       root = "D:\scsa_work\repos";            prefix = "scsa_work/repos";           exclude = '\\__pycache__\\|\\checkpoint\\|\.pyc$' },
  @{ tag = "runs";        root = "D:\scsa_work\runs";             prefix = "scsa_work/runs";            exclude = '\\vhd_cache\\' }
)
$rows = New-Object System.Collections.Generic.List[string]
$summary = New-Object System.Collections.Generic.List[string]
$total = 0
foreach ($s in $sets) {
  if (-not (Test-Path $s.root)) { $summary.Add(("{0,-11} MISSING {1}" -f $s.tag, $s.root)); continue }
  $files = Get-ChildItem $s.root -Recurse -File | Where-Object { $_.FullName -notmatch $s.exclude }
  $bytes = ($files | Measure-Object Length -Sum).Sum; $total += $bytes
  $summary.Add(("{0,-11} {1,8:N2} GB {2,6} files  {3}" -f $s.tag, ($bytes/1GB), $files.Count, $s.root))
  foreach ($f in $files) {
    $rel = $s.prefix + "/" + $f.FullName.Substring($s.root.Length).TrimStart('\').Replace('\', '/')
    $h = if ($NoHash) { "-" } else { (Get-FileHash $f.FullName -Algorithm SHA256).Hash.ToLower() }
    $rows.Add("$rel`t$($f.Length)`t$h")
  }
}
$summary.Add(("{0,-11} {1,8:N2} GB" -f "TOTAL", ($total/1GB)))
[System.IO.File]::WriteAllLines("$out\manifest.tsv", $rows, (New-Object System.Text.UTF8Encoding $false))
[System.IO.File]::WriteAllLines("$out\summary.txt", $summary, (New-Object System.Text.UTF8Encoding $false))
$summary
"manifest rows: $($rows.Count) -> $out\manifest.tsv"

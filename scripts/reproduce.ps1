param([Parameter(Mandatory)][ValidateSet("parseq","abinet")][string]$Recognizer,
[Parameter(Mandatory)][string]$Upstream,[Parameter(Mandatory)][string]$Anchor,
[Parameter(Mandatory)][string]$TextZoom,[Parameter(Mandatory)][string]$Evaluation)
$ErrorActionPreference="Stop"
$lastSeed=if($Recognizer -eq "parseq"){9}else{4}
foreach($seed in 0..$lastSeed){
 foreach($method in "plain_ft","kd_only","deg_only","acrd"){
  $out="runs/$Recognizer/$method/$seed"
  python -B scripts/train.py --config "configs/$Recognizer.json" --upstream $Upstream --anchor $Anchor --train "$TextZoom/train1" "$TextZoom/train2" --seed $seed --method $method --output $out
  if($LASTEXITCODE){throw "Training failed"}
  python -B scripts/interpolate.py --anchor $Anchor --student "$out/last.pt" --alpha .75 --output "$out/alpha075.pt"
  if($LASTEXITCODE){throw "Interpolation failed"}
  foreach($v in "last","alpha075"){
   python -B scripts/evaluate.py --config "configs/$Recognizer.json" --upstream $Upstream --weights "$out/$v.pt" --datasets $Evaluation --seed $seed --output "$out/$v.csv"
   if($LASTEXITCODE){throw "Evaluation failed"}
  }
 }
}

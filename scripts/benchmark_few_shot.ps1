# 1, 2 and 4 shots on the three datasets, mean of three support draws.
param(
    [string]$MvtecPath = 'datasets/mvtec_ad',
    [string]$VisaPath = 'datasets/visa_1cls',
    [string]$Mvtec2Path = 'datasets/mvtec_ad_2',
    [string]$ModelCkpt = 'weights/model.safetensors'
)
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try {
    foreach ($d in @(@('mvtec_ad', $MvtecPath), @('visa', $VisaPath), @('mvtec_ad2', $Mvtec2Path))) {
        python main.py --dataset_name $d[0] --dataset_path $d[1] --model_ckpt $ModelCkpt --k_shot 1 2 4 --seed 0 1 2
        if ($LASTEXITCODE -ne 0) { throw "main.py failed on $($d[0])" }
    }
} finally { Pop-Location }

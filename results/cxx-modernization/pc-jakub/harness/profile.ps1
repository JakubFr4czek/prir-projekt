param([string]$Build)
$env:PATH=(Resolve-Path ..\2026-11-24-act-as-the-test-sub-06b639e8\cuda\bin).Path+';'+$env:PATH
$profileBin=(Get-ChildItem -Recurse nsight -Filter ncu.bat | Select-Object -First 1).FullName
$sections=Join-Path (Split-Path $profileBin) sections
& $profileBin --section-folder $sections --kernel-name 'regex:fused_all' --launch-count 1 --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis --section WarpStateStats --csv --log-file "logs/ncu-$Build-user.csv" ".\b-$Build\pipeline_cuda.exe" --input ..\2026-11-24-act-as-the-test-sub-43c14ef8\frames --reference ..\2026-11-24-act-as-the-test-sub-43c14ef8\reference --slots 1 --tile 32x16 --variant F3 --sigma 1 --radius 3 --threshold 100 --warmup 0 --frames 1 --hz 0 --csv "logs/ncu-app-$Build-user.csv"
Write-Output "Profiler exit $LASTEXITCODE"
Get-Content "logs/ncu-$Build-user.csv" -Tail 6

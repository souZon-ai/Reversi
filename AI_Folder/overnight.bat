@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
findstr /C:"adam_betas" train_value.py >nul || (echo OLD train_value.py: please replace it with the new one > overnight_log.txt & goto :end)
powercfg /change standby-timeout-ac 0
powercfg /change standby-timeout-dc 0
python test_pc_torch.py > test_result.txt 2>&1
python train_value.py --method pc --optimizer adam --lr-list 0.01 0.003 0.001 0.0003 --seeds 0 --train-games-list all --updates 5000 --eval-every 250 --out-dir pcadam_lr > pcadam_lr_log.txt 2>&1
powercfg /change standby-timeout-ac 30
powercfg /change standby-timeout-dc 15
powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)"
:end
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE) { throw "Failed: $args" } }

Run git submodule update --init
Run py -3.10 -m venv .venv
Run $py -m pip install --upgrade pip
Run $py -m pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
Get-Content vendor\seed-vc\requirements.txt | Where-Object { $_ -notmatch '^torch' } | Set-Content .venv\requirements.txt
Run $py -m pip install -r .venv\requirements.txt
Run $py -m pip install sounddevice
Run $py -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.cuda.get_device_name(0))"

Push-Location vendor\seed-vc
Run $py inference.py --source "examples\source\Wiz Khalifa,Charlie Puth - See You Again [vocals]_[cut_28sec].wav" --target examples\reference\s1p1.wav --output "$PSScriptRoot\out\smoke" --f0-condition True --diffusion-steps 25
Pop-Location
Get-ChildItem out\smoke

param([int]$Port=8503,[string]$Db,[switch]$NoBrowser)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$python=Join-Path $PSScriptRoot '.venv-embedding/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)){throw 'Missing .venv-embedding'}
if ($Db){$env:PAPERMIND_V3_DB=[IO.Path]::GetFullPath($Db)}
$env:PYTHONUTF8='1'
& $python -B -m streamlit run v3/app.py --server.address 127.0.0.1 --server.port $Port --server.headless ($NoBrowser.ToString().ToLowerInvariant())
exit $LASTEXITCODE

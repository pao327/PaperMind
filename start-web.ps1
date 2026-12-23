param(
    [string]$Db,
    [int]$Port = 8501,
    [switch]$PromptKey,
    [switch]$NoBrowser
)
$ErrorActionPreference='Stop'
$root = $PSScriptRoot
Set-Location -LiteralPath $root
$python = Join-Path $root '.venv-embedding/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'PaperMind .venv-embedding is missing.' }
if (-not $Db -and -not $PromptKey) {
    $listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Where-Object LocalAddress -eq '127.0.0.1' | Select-Object -First 1
    if ($listener) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
        $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($process.ParentProcessId)"
        if (($process.ExecutablePath -ieq $python -or $parent.ExecutablePath -ieq $python) -and $process.CommandLine -match 'streamlit run streamlit_app\.py') {
            $url = "http://127.0.0.1:$Port"
            Write-Output "PaperMind is already available at $url"
            if (-not $NoBrowser) { Start-Process $url -WindowStyle Hidden }
            exit 0
        }
    }
}
& $python -c "import importlib.util, streamlit; assert hasattr(streamlit, 'pdf') and importlib.util.find_spec('streamlit_pdf')"
if ($LASTEXITCODE) {
    & $python -m pip install -r requirements-web.txt
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
if ($Db) { $env:PAPERMIND_WEB_DB = [IO.Path]::GetFullPath($Db) }
if ($PromptKey -and -not $env:DEEPSEEK_API_KEY) {
    $secureKey = Read-Host 'DeepSeek API key (hidden)' -AsSecureString
    $env:DEEPSEEK_API_KEY = [Net.NetworkCredential]::new('', $secureKey).Password
    Remove-Variable secureKey
}
$env:PYTHONUTF8 = '1'
& $python -m streamlit run streamlit_app.py --server.port $Port --server.headless ($NoBrowser.ToString().ToLowerInvariant())
exit $LASTEXITCODE

[CmdletBinding()]
param([string]$Python, [string]$InstallRoot = $env:KYLINMEMORY_DSH_ROOT, [switch]$WithCrypto, [switch]$WithOpenAI)
$ErrorActionPreference = 'Stop'
if (!$InstallRoot) { $InstallRoot = Join-Path $env:LOCALAPPDATA 'KylinMemory\DSH' }
if ($InstallRoot -notmatch '^(?:[A-Za-z]:[\\/]|\\\\)') { throw 'Use an absolute DSH installation directory.' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$venv = Join-Path $InstallRoot 'venv'
$exe = Join-Path $venv 'Scripts\python.exe'
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Program (exit $LASTEXITCODE)" }
}
if (!(Test-Path -LiteralPath $exe)) {
    if (!$Python) {
        if (Get-Command py.exe -ErrorAction SilentlyContinue) {
            $Python = & py.exe -3 -I -c 'import sys; print(sys.executable)'
        } else { $Python = 'python.exe' }
    }
    Invoke-Checked $Python @('-I','-c','import sys; assert sys.version_info >= (3,11) and sys.maxsize > 2**32')
    Invoke-Checked $Python @('-I','-m','venv',$venv)
}
# Build from a clean tree so upgrades cannot package obsolete build/lib files.
$stage = Join-Path $InstallRoot ('kylinmemory-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    foreach ($item in @('pyproject.toml', 'README.md', 'LICENSE', 'src')) {
        Copy-Item -LiteralPath (Join-Path $repo $item) -Destination $stage -Recurse
    }
    # WithCrypto is accepted for compatibility with earlier install commands.
    $extras = @('crypto')
    if ($WithOpenAI) { $extras += 'openai' }
    $package = $stage + '[' + ($extras -join ',') + ']'
    Invoke-Checked $exe @('-I','-m','pip','install','--disable-pip-version-check','--no-input','--cache-dir',(Join-Path $InstallRoot 'pip-cache'),$package)
} finally {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
Invoke-Checked $exe @('-I','-u','-X','utf8',(Join-Path $PSScriptRoot 'worker.py'),'--self-test',$InstallRoot)
Write-Output "Python runtime ready. Plugin directory for DSH install_bundle: $PSScriptRoot"

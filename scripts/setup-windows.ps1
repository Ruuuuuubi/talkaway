# TalkAway - Windows setup.
# Started by "Install TalkAway.cmd". Installs uv (Python manager) if it is missing, installs the
# app's Python packages into this folder, and adds "TalkAway" to the Start menu and the Desktop.
# Nothing outside this folder is changed except uv itself and the two shortcuts.
# The speech and translation models download on the first start (1.5 to 4.5 GB).

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\uv.exe",
        "$env:USERPROFILE\.local\bin\uv.exe",
        "$env:USERPROFILE\.cargo\bin\uv.exe"
    )
    $candidates += Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_*\uv.exe" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
    foreach ($c in $candidates) { if ($c -and (Test-Path $c)) { return $c } }
    return $null
}

Write-Host ""
Write-Host "TalkAway setup" -ForegroundColor Cyan
Write-Host "Folder: $root"
Write-Host ""

$uv = Find-Uv
if (-not $uv) {
    Write-Host "Step 1 of 3: installing uv (the Python manager) with winget ..."
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host "winget is missing. Install 'App Installer' from the Microsoft Store, then run this again." -ForegroundColor Red
        exit 1
    }
    winget install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements
    $uv = Find-Uv
    if (-not $uv) {
        Write-Host "uv was installed but cannot be found yet. Close this window and run the installer again." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "Step 1 of 3: uv found ($uv)"
}

Write-Host "Step 2 of 3: installing the app's packages (about 1 GB, a few minutes the first time) ..."
& $uv sync --directory "$root"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing the packages failed. Check the internet connection and run this again." -ForegroundColor Red
    exit 1
}

Write-Host "Step 3 of 3: adding the TalkAway shortcut to the Start menu and the Desktop ..."
$target = Join-Path $root ".venv\Scripts\talkaway-gui.exe"
if (-not (Test-Path $target)) {
    Write-Host "The app starter was not created ($target)." -ForegroundColor Red
    exit 1
}
$shell = New-Object -ComObject WScript.Shell
$places = @(
    [Environment]::GetFolderPath("Programs"),
    [Environment]::GetFolderPath("Desktop")
)
foreach ($dir in $places) {
    # The app was called "Translator" before: remove that shortcut if it belongs to this folder.
    $old = Join-Path $dir "Translator.lnk"
    if ((Test-Path $old) -and $shell.CreateShortcut($old).TargetPath.StartsWith($root, "OrdinalIgnoreCase")) { Remove-Item $old }
    $lnk = $shell.CreateShortcut((Join-Path $dir "TalkAway.lnk"))
    $lnk.TargetPath = $target
    $lnk.WorkingDirectory = $root
    $lnk.IconLocation = Join-Path $root "src\translator\static\talkaway.ico"
    $lnk.Description = "Talk with someone who speaks another language"
    $lnk.Save()
}

Write-Host ""
Write-Host "Done. Start the app from 'TalkAway' in the Start menu or on the Desktop." -ForegroundColor Green
Write-Host "The first start downloads the speech and translation models (1.5 to 4.5 GB) and opens in your browser."
$data = Join-Path $env:LOCALAPPDATA "talkaway"
$before = Join-Path $env:LOCALAPPDATA "offline-translator"  # the folder's name in earlier versions
if ((Test-Path $before) -and -not (Test-Path $data)) { $data = $before }
Write-Host "Log file: $data\cache\app.log"

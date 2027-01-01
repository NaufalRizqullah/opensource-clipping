# Run from an extracted editor package on a Docker host with Linux containers.
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0)]
    [ValidateSet('Verify','Install','Start','Stop','Check','Backup','CheckBackup','Restore')]
    [string]$Action,
    [ValidatePattern('^[a-z0-9][a-z0-9_-]*$')][string]$Project = 'osc-local',
    [ValidateRange(1,65535)][int]$Port = 5173,
    [string]$Archive,
    [switch]$Vision,
    [switch]$AutoClip,
    [switch]$LibraryOnly
)
$ErrorActionPreference = 'Stop'
$image = 'osc-backend:editor-v5'
$base = 'osc-editor-v5.tar'
$extra = 'osc-editor-v5-vision.tar'
$compose = @('compose','-p',$Project,'-f',(Join-Path $PSScriptRoot 'docker-compose.offline.yml'))
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'osc-editor-auto.tar')) { $AutoClip = $true }
if ($AutoClip) {
    if ($Vision) { throw 'Auto Clip sudah menyertakan deteksi kamera. Gunakan tanpa -Vision.' }
    $image = 'osc-backend:editor-auto'
    $base = 'osc-editor-auto.tar'
    $compose += @('-f',(Join-Path $PSScriptRoot 'docker-compose.auto.yml'))
}
if ($Vision) { $compose += @('-f',(Join-Path $PSScriptRoot 'docker-compose.vision.yml')) }
$volumes = 'uploads','outputs','editor','fonts'

function Invoke-EditorDocker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "Docker gagal ($LASTEXITCODE)." }
}
function Test-EditorPackage {
    $files = @($base,'docker-compose.offline.yml','editor-offline.ps1')
    if ($AutoClip) { $files += 'docker-compose.auto.yml' }
    if ($Vision) { $files += @($extra,'docker-compose.vision.yml') }
    $manifest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'SHA256SUMS.txt')
    foreach ($file in $files) {
        $lines = @($manifest | Where-Object { $_.EndsWith("  $file") })
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $PSScriptRoot $file)).Hash
        if ($lines.Count -ne 1 -or $lines[0] -ne "$hash  $file") { throw "Checksum salah untuk $file." }
        Write-Output "SHA256 OK $file"
    }
}
function Test-EditorService {
    $result = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/editor/ready" -TimeoutSec 10
    if (-not $result.offline -or $result.release -ne 'editor-v5' -or
        ($result.capabilities.generation -ne ($AutoClip -and -not $LibraryOnly))) {
        throw 'Periksa port dan image editor offline.'
    }
    if ($LibraryOnly -ne ($result.mode -eq 'library')) { throw 'Mode editor berbeda.' }
    if (-not $LibraryOnly -and (-not $result.ready -or -not $result.capabilities.composition)) {
        throw 'Editor belum siap.'
    }
    $internal = Invoke-EditorDocker network inspect "$($Project)_media" --format '{{.Internal}}'
    if ($internal -ne 'true') { throw 'Jaringan media harus internal.' }
    Write-Output "http://127.0.0.1:$Port/  $($result.release)  $($result.mode)"
    foreach ($issue in $result.issues) { Write-Warning $issue.message }
}
function Invoke-VolumeArchive([string]$Operation) {
    if (-not $Archive) { throw 'Tentukan -Archive dengan direktori cadangan.' }
    $dir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Archive)
    $run = @('run','--rm','--network','none','--pull','never','--read-only')
    if ($Operation -eq 'backup') {
        if (Test-Path -LiteralPath $dir) { throw 'Pilih nama folder cadangan baru.' }
        $existing = @(Invoke-EditorDocker volume ls -q)
        foreach ($key in $volumes) {
            $volume = "$($Project)_$key"
            if ($volume -cnotin $existing) { throw "Volume tidak ditemukan: $volume" }
            if (Invoke-EditorDocker ps -q --filter "volume=$volume") {
                throw "Hentikan layanan dengan Stop sebelum membuat cadangan."
            }
        }
        $null = New-Item -ItemType Directory -Path $dir
        $run += @('--mount',"type=bind,src=$dir,dst=/archive")
    } else {
        if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw 'Folder cadangan tidak ditemukan.' }
        $run += @('--mount',"type=bind,src=$dir,dst=/archive,readonly")
    }
    if ($Operation -eq 'restore') {
        $existing = @(Invoke-EditorDocker volume ls -q)
        foreach ($key in $volumes) {
            if ("$($Project)_$key" -cin $existing) { throw 'Gunakan nama proyek baru. Volume lama dilindungi.' }
        }
        if (Invoke-EditorDocker ps -aq --filter "label=com.docker.compose.project=$Project") {
            throw 'Proyek tujuan sudah ada.'
        }
        Invoke-EditorDocker @run $image python -B -m web.api.editor.archive verify
        Invoke-EditorDocker @compose create --no-build --pull never
    }
    if ($Operation -ne 'verify') {
        foreach ($key in $volumes) {
            $volume = "$($Project)_$key"
            $mount = "type=volume,src=$volume,dst=/library/$key"
            if ($Operation -eq 'backup') { $mount += ',readonly' }
            $run += @('--mount',$mount)
        }
    }
    Invoke-EditorDocker @run $image python -B -m web.api.editor.archive $Operation
}

$oldPort, $oldEnabled = $env:OSC_WEB_PORT, $env:OSC_WEB_EDITOR
try {
    $env:OSC_WEB_PORT = "$Port"
    $env:OSC_WEB_EDITOR = if ($LibraryOnly) { '0' } else { '1' }
    switch ($Action) {
        Verify { Test-EditorPackage }
        Install {
            Test-EditorPackage
            Invoke-EditorDocker image load --input (Join-Path $PSScriptRoot $base)
            if ($Vision) { Invoke-EditorDocker image load --input (Join-Path $PSScriptRoot $extra) }
        }
        Start {
            Invoke-EditorDocker @compose up -d --no-build --pull never --wait
            Test-EditorService
        }
        Check { Test-EditorService }
        Stop { Invoke-EditorDocker @compose stop }
        Backup { Invoke-VolumeArchive 'backup' }
        CheckBackup { Invoke-VolumeArchive 'verify' }
        Restore { Invoke-VolumeArchive 'restore' }
    }
} finally {
    $env:OSC_WEB_PORT, $env:OSC_WEB_EDITOR = $oldPort, $oldEnabled
}

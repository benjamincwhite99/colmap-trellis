[CmdletBinding()]
param(
    [string]$InputVideo = 'jobs-ai/phase-b-phoenix/raw/IMG_1901.MOV',
    [string]$JobDir = 'jobs-ai/phoenix-hq500k-rebuild-NEW',
    [string]$RunId = 'phoenix-core-hq500k-rebuild-NEW',
    [string]$Distro = 'Ubuntu-24.04',
    [string]$Python = '/home/ben/photo3d-pipeline/.venv/bin/python',
    [switch]$Resume,
    [switch]$PrintOnly
)

$ErrorActionPreference = 'Stop'

$workspaceRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$wslWorkspace = '/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker'
$immutableJob = 'jobs-ai/stage2-phoenix-core-v1-20260715'
$immutableRun = 'phoenix-core-hq500k-v1'

function Resolve-WorkspacePath([string]$RelativePath) {
    if ([IO.Path]::IsPathRooted($RelativePath)) {
        throw "Use a path relative to the workspace: $RelativePath"
    }
    $full = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $RelativePath))
    $prefix = $workspaceRoot.TrimEnd('\') + '\'
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path leaves the workspace: $RelativePath"
    }
    return $full
}

$inputWindows = Resolve-WorkspacePath $InputVideo
$jobWindows = Resolve-WorkspacePath $JobDir

if (-not (Test-Path -LiteralPath $inputWindows -PathType Leaf)) {
    throw "Input video does not exist: $inputWindows"
}
if ($JobDir.TrimEnd('/','\') -ieq $immutableJob -or $RunId -eq $immutableRun) {
    throw 'The known-good Phoenix job and run are immutable. Choose a new JobDir and RunId.'
}
if ((Test-Path -LiteralPath $jobWindows) -and -not $Resume) {
    throw "JobDir already exists. Choose a new directory or pass -Resume: $jobWindows"
}

$inputWsl = $InputVideo.Replace('\','/')
$jobWsl = $JobDir.Replace('\','/')
$pipelineArgs = @(
    'hq500k_pipeline.py',
    '--input', $inputWsl,
    '--job-dir', $jobWsl,
    '--run-id', $RunId
)
if ($Resume) {
    $pipelineArgs += '--resume'
}
$wslArgs = @(
    '-d', $Distro,
    '--cd', $wslWorkspace,
    'env', "PYTHONPATH=$wslWorkspace/colmap-trellis",
    $Python
) + $pipelineArgs

function Quote-Display([string]$Value) {
    if ($Value -match '[\s"]') {
        return '"' + $Value.Replace('"', '\"') + '"'
    }
    return $Value
}

$display = 'wsl.exe ' + (($wslArgs | ForEach-Object { Quote-Display $_ }) -join ' ')
Write-Host 'Classical HQ 500K path: video -> COLMAP detail_strict -> strict fusion -> Poisson -> Stage 2 500K export'
Write-Host "Job: $jobWindows"
Write-Host "Run: $RunId"
Write-Host $display

if ($PrintOnly) {
    return
}

& wsl.exe @wslArgs
if ($LASTEXITCODE -ne 0) {
    throw "HQ 500K pipeline failed with exit code $LASTEXITCODE"
}

$exportRoot = Join-Path $jobWindows "stage2\runs\$RunId\exports"
Write-Host "STL: $(Join-Path $exportRoot 'model_normalized.stl')"
Write-Host "GLB: $(Join-Path $exportRoot 'model_hq.glb')"

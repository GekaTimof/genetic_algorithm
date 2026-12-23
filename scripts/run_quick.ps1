param([switch]$TestsOnly)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$previous = Get-Location
try {
    Set-Location $root
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (!(Test-Path $vswhere)) { throw 'Visual Studio Installer / vswhere not found' }
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'MSVC C++ tools not found' }
    $tools = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin'
    $cmake = Join-Path $tools 'cmake.exe'
    $ctest = Join-Path $tools 'ctest.exe'
    if (!(Test-Path $cmake)) { throw 'CMake not found in Visual Studio installation' }
    $cuda = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
    if (!$cuda) { $cuda = $env:CUDA_PATH }
    if (!$cuda -or !(Test-Path (Join-Path $cuda 'bin\nvcc.exe'))) { throw 'CUDA Toolkit not found' }
    $env:CUDA_PATH = $cuda
    $versionName = 'CUDA_PATH_' + (Split-Path -Leaf $cuda).ToUpper().Replace('.', '_')
    [Environment]::SetEnvironmentVariable($versionName, $cuda, 'Process')
    $logDirectory = Join-Path $root ('results\environment\verification_' + (Get-Date -Format 'yyyyMMdd_HHmmss_ffff'))
    New-Item -ItemType Directory -Path $logDirectory | Out-Null
    & $cmake -S . -B build -G 'Visual Studio 17 2022' -A x64 2>&1 | Tee-Object -FilePath (Join-Path $logDirectory 'configure.log')
    if ($LASTEXITCODE -ne 0) { throw 'CMake configure failed' }
    & $cmake --build build --config Release 2>&1 | Tee-Object -FilePath (Join-Path $logDirectory 'build.log')
    if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
    & $ctest --test-dir build -C Release --output-on-failure --verbose 2>&1 | Tee-Object -FilePath (Join-Path $logDirectory 'tests.log')
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
    if (!$TestsOnly) {
        & .\build\Release\classic_ga.exe --config configs/classic/quick.cfg 2>&1 | Tee-Object -FilePath (Join-Path $logDirectory 'run.log')
        if ($LASTEXITCODE -ne 0) { throw 'Classic run failed' }
    }
    Write-Output "Verification logs: $logDirectory"
} finally {
    Set-Location $previous
}

[CmdletBinding()]
param(
    [string]$Destination = (Join-Path $PSScriptRoot '../target/vulkan-upstream/bin'),
    [string]$VulkanArchive = '',
    [string]$VulkanVcRedistDir = $env:VCToolsRedistDir,
    [switch]$IncludeVulkanWd,
    [switch]$IncludeVulkanCharacterModels,
    [switch]$IncludeVulkanBlip
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Destination = [IO.Path]::GetFullPath($Destination)
[IO.Directory]::CreateDirectory($Destination) | Out-Null

# Share the verified archive and incremental native builds between run.bat and jpackage.
$asset = 'sd-master-f296cb0-bin-win-vulkan-x64.zip'
$digest = '00f1093279b64a1a4b3a14d8cb7b6fe1920cb8eda31f2fde30e17546fbf8e78d'
if (-not $VulkanArchive) {
    $cache = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../target'))
    [IO.Directory]::CreateDirectory($cache) | Out-Null
    $VulkanArchive = Join-Path $cache 'sd-vulkan.zip'
    if (-not [IO.File]::Exists($VulkanArchive)) {
        $part = "$VulkanArchive.$([Guid]::NewGuid()).part"
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1129-f296cb0/$asset" -OutFile $part
            if ((Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $digest) { throw 'Vulkan archive checksum mismatch.' }
            [IO.File]::Move($part, $VulkanArchive)
        } finally {
            if ([IO.File]::Exists($part)) { [IO.File]::Delete($part) }
        }
    }
}
$VulkanArchive = (Resolve-Path -LiteralPath $VulkanArchive).Path
if ((Get-FileHash -LiteralPath $VulkanArchive -Algorithm SHA256).Hash -ne $digest) { throw "Vulkan archive checksum mismatch: $VulkanArchive" }

# The worker loads the Vulkan backend and ggml's host buffer support. Only the
# patched stable-diffusion.dll can provide every symbol used by the worker.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead($VulkanArchive)
try {
    $files = @('ggml-base.dll','ggml.dll','ggml-vulkan.dll','libsharpyuv.dll','libwebp.dll',
        'libwebpdemux.dll','libwebpmux.dll','webm.dll','ggml.txt','stable-diffusion.cpp.txt','libwebp.txt','libwebm.txt')
    $files += @($archive.Entries.FullName | Where-Object { $_ -match '^ggml-cpu-[a-z0-9]+\.dll$' })
    foreach ($name in $files) {
        $entry = $archive.GetEntry($name)
        if (-not $entry) { throw "Vulkan archive is missing $name" }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $Destination $name), $true)
    }
} finally { $archive.Dispose() }
& (Join-Path $PSScriptRoot 'build_vulkan_native.ps1') -Destination $Destination

if (-not $VulkanVcRedistDir) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($vs) {
            $redist = Get-ChildItem -Directory (Join-Path $vs 'VC/Redist/MSVC') | Where-Object { $_.Name -match '^14\.[\d.]+$' } |
                Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
            if ($redist) { $VulkanVcRedistDir = $redist.FullName }
        }
    }
}
if (-not $VulkanVcRedistDir) { throw 'Pass the Visual C++ redistributable directory (VC/Redist/MSVC/<version>) with -VulkanVcRedistDir.' }
foreach ($name in 'msvcp140.dll','msvcp140_codecvt_ids.dll','vcruntime140.dll','vcruntime140_1.dll','vcomp140.dll') {
    $component = if ($name -eq 'vcomp140.dll') { 'OpenMP' } else { 'CRT' }
    $dll = Get-ChildItem -File -Path (Join-Path $VulkanVcRedistDir "x64/Microsoft.VC14?.$component/$name") |
        Sort-Object FullName -Descending | Select-Object -First 1
    if (!$dll) { throw "Required x64 runtime missing: $name" }
    Copy-Item -LiteralPath $dll.FullName -Destination $Destination
}
& (Join-Path $PSScriptRoot 'build_vulkan_ncnn.ps1') -Destination $Destination -IncludeWeights:$IncludeVulkanWd -IncludeCharacterWeights:$IncludeVulkanCharacterModels -IncludeBlip:$IncludeVulkanBlip

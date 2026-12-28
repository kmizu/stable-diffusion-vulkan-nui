[CmdletBinding()]
param([Parameter(Mandatory)][string]$Destination,
      [string]$Cache = (Join-Path $PSScriptRoot '../target/sdv-native-build'))
$ErrorActionPreference = 'Stop'
$revision = 'f296cb047ea358620167712e0b58ed79aae0791b'
$Cache = [IO.Path]::GetFullPath($Cache)
$source = Join-Path $Cache 'source'
$build = Join-Path $Cache 'build'
$patch = (Resolve-Path (Join-Path $PSScriptRoot '../native/stable-diffusion/clip-vision.patch')).Path
function Run([string]$exe, [string[]]$arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe failed ($LASTEXITCODE)" }
}
[IO.Directory]::CreateDirectory($Cache) | Out-Null
if (!(Test-Path "$source/.git")) {
    Run git @('init',$source)
    Run git @('-C',$source,'remote','add','origin','https://github.com/leejet/stable-diffusion.cpp.git')
}
if ((git -C $source rev-parse --verify --quiet HEAD) -ne $revision) {
    Run git @('-C',$source,'fetch','--depth=1','origin',$revision)
    Run git @('-C',$source,'checkout','--detach',$revision)
}
Run git @('-C',$source,'submodule','update','--init','--depth','1','ggml')
$patchDir=Split-Path $patch
$patches = @('clip-vision.patch','svd.patch','conditioning-stats.patch','mask-conditioning.patch','unet-hooks.patch','dynamic-threshold.patch','clip-io-options.patch','clip-io-tokens.patch','multidiffusion.patch','latent-modifier.patch','control-resized-features.patch','negpip.patch','fooocus-inpaint.patch','cd-tuner.patch','tgate.patch','deepcache.patch','fast-cache.patch','reference.patch','agent-attention.patch','unet-only-attention.patch','lllite.patch','lllite-batch.patch','lllite-conditioning.patch','llul.patch','characteristic.patch','composable-cfg.patch','composable-lora-trace.patch','scheduled-lora-weights.patch','lora-layer-trace.patch','lora-layer-grouping.patch','aesthetic-clip-train.patch','aesthetic-text-slerp.patch','aesthetic-lora.patch','aesthetic-checkpoint-formats.patch','signed-cfg-schedule.patch','smoothed-energy-guidance.patch','incantations-pag.patch','incantations-scfg.patch','incantations-t2i-zero.patch')
# Compose the patches against the pinned Git tree. Only rewrite sources whose blob changes.
$patches += 'packaged-vulkan.patch'
$patches += 'streaming-progress.patch'
$patches += 'anima-text-lora.patch'
$oldIndex = $env:GIT_INDEX_FILE
$patchIndex = Join-Path $Cache ("patches-" + [guid]::NewGuid() + ".index")
try {
    $env:GIT_INDEX_FILE = $patchIndex
    Run git @('-C',$source,'read-tree',$revision)
    foreach ($name in $patches) {
        Run git @('-C',$source,'apply','--cached',(Join-Path $patchDir $name))
    }
    $files = @(git -C $source diff --cached --name-only $revision)
    foreach ($file in $files) {
        $expected = git -C $source rev-parse ":$file"
        $actual = if (Test-Path -LiteralPath (Join-Path $source $file)) { git -C $source hash-object "--path=$file" $file } else { '' }
        if ($actual -ne $expected) { Run git @('-C',$source,'checkout-index','--force','--',$file) }
    }
} finally {
    $env:GIT_INDEX_FILE = $oldIndex
    if (Test-Path -LiteralPath $patchIndex) { Remove-Item -LiteralPath $patchIndex }
}
$cmakeCommand = Get-Command cmake.exe -ErrorAction SilentlyContinue
$cmake = if ($cmakeCommand) { $cmakeCommand.Source } else { $null }
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json | ConvertFrom-Json | Select-Object -First 1
if (!$vs) { throw 'Visual Studio x64 C++ Build Tools are required.' }
$generator = switch (([version]$vs.installationVersion).Major) {
    17 { 'Visual Studio 17 2022' }
    18 { 'Visual Studio 18 2026' }
    default { throw "Unsupported Visual Studio version: $($vs.installationVersion)" }
}
if (!$cmake -or !(& $cmake --help | Select-String -SimpleMatch $generator)) {
    $cmake = Join-Path $vs.installationPath 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
}
# Compile sd.cpp's own Vulkan kernels as well as loading the external ggml Vulkan backend.
# ConvRot text encoders require the Vulkan INT8 extensions even with GGML_BACKEND_DL.
$glslc = (Get-Command glslc.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source)
if (!$glslc -and $env:VULKAN_SDK) { $glslc = Join-Path $env:VULKAN_SDK 'Bin/glslc.exe' }
if (!$glslc) { $glslc = Join-Path $PSScriptRoot '../target/vulkan-sdk/Bin/glslc.exe' }
if (!(Test-Path -LiteralPath $glslc -PathType Leaf)) {
    throw 'Install the Vulkan SDK with glslc or put glslc.exe on PATH to build the Vulkan extensions.'
}
Run $cmake @('-S',$source,'-B',$build,'-G',$generator,'-A','x64','-DSD_BUILD_SHARED_LIBS=ON','-DSD_BUILD_SHARED_GGML_LIB=ON','-DSD_BUILD_EXAMPLES=OFF','-DSD_WEBP=OFF','-DSD_WEBM=OFF','-DGGML_BACKEND_DL=ON','-DGGML_NATIVE=OFF','-DSD_CUDA=OFF','-DGGML_CUDA=OFF','-DSD_VULKAN=ON','-DSDV_EXTERNAL_GGML_VULKAN=ON',"-DVulkan_GLSLC_EXECUTABLE:FILEPATH=$([IO.Path]::GetFullPath($glslc))")
Run $cmake @('--build',$build,'--config','Release','--target','stable-diffusion','--parallel','4')
$inference = Join-Path $build 'bin/Release/stable-diffusion.dll'
$binary = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($inference))
foreach ($kernel in 'sd.quantize_i8_convrot.vulkan.v1','sd.linear_i8.vulkan.v1') {
    if (!$binary.Contains($kernel)) { throw "The inference DLL is missing the Vulkan kernel $kernel." }
}
[IO.Directory]::CreateDirectory($Destination) | Out-Null
Copy-Item -LiteralPath $inference -Destination $Destination -Force

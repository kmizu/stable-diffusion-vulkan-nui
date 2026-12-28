#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$Checkpoint,
    [Parameter(Mandatory)][string]$Family,
    [ValidateRange(256,2048)][int]$Side = 512,
    [ValidateRange(1,150)][int]$Steps,
    [hashtable]$Components = @{},
    [string]$OutputRoot = (Join-Path $PSScriptRoot '../../outputs/vulkan-package-checks'),
    [string]$Profile,
    [ValidateSet('auto','gpu','model_offload','sequential_offload')][string]$VramMode = 'auto',
    [ValidateRange(0,2147483647)][int]$VramBudgetGib = 0,
    [switch]$VaeTiling,
    [ValidateRange(1,180)][int]$GenerationTimeoutMinutes = 15,
    [ValidateRange(0,30)][double]$CfgScale,
    [string]$Lora,
    [ValidateRange(-10,10)][double]$LoraWeight = 1.0,
    [string]$LoraPrompt,
    [ValidateRange(1,150)][int]$LoraSteps,
    [ValidateRange(0,30)][double]$LoraCfg,
    [string]$InitImage,
    [string]$SecondInitImage,
    [ValidateRange(0,1)][double]$Strength = 0.75
)
# Exercise the extracted launcher's public stdio protocol with a fresh, isolated app home.
$ErrorActionPreference = 'Stop'
$exe = Get-Item -LiteralPath $Executable
$model = Get-Item -LiteralPath $Checkpoint
$root = [IO.Path]::GetFullPath((Join-Path $OutputRoot ([Guid]::NewGuid().ToString('N'))))
$settings = @{
    model_dirs = @{ checkpoints = @($model.DirectoryName) }
    vram_mode = $VramMode
    vulkan_vram_budget_gib = $VramBudgetGib
    vae_tiling = $VaeTiling.IsPresent
    vulkan_components = $Components
}
if ($Lora) {
    if (!$InitImage -or !$SecondInitImage) { throw '-Lora requires -InitImage and -SecondInitImage' }
    $adapter = Get-Item -LiteralPath $Lora
    $sources = Get-Item -LiteralPath $InitImage,$SecondInitImage
    if ($sources[0].FullName -eq $sources[1].FullName) { throw 'Choose two different input images' }
    $settings.model_dirs.lora = @($adapter.DirectoryName)
    $settings.preview_every = 0
    $Side = 512
}
[IO.Directory]::CreateDirectory((Join-Path $root 'config')) | Out-Null
$settings | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $root 'config/settings.json') -Encoding utf8NoBOM
$start = [Diagnostics.ProcessStartInfo]::new($exe.FullName)
$start.WorkingDirectory = $exe.DirectoryName
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.RedirectStandardInput = $start.RedirectStandardOutput = $start.RedirectStandardError = $true
$start.StandardInputEncoding = $start.StandardOutputEncoding = $start.StandardErrorEncoding = [Text.UTF8Encoding]::new($false)
foreach ($arg in '--mcp','--home',$root) { $start.ArgumentList.Add($arg) }
foreach ($key in 'SDFX_HOME','SDFX_VULKAN_LIBRARY_DIR','SDFX_VULKAN_JAVA','JAVA_HOME','CUDA_PATH') {
    [void]$start.Environment.Remove($key)
}
$start.Environment['PATH'] = "$env:SystemRoot\System32;$env:SystemRoot"
$start.Environment['CUDA_VISIBLE_DEVICES'] = '-1'
$start.Environment['SDFX_VULKAN_OFFLINE'] = 'true'
$proc = [Diagnostics.Process]::Start($start)
# Keep stderr visible while a long sampling pass is running.
$log = [IO.FileStream]::new((Join-Path $root 'launcher.log'), 'Create', 'Write', 'Read', 1)
$copy = $proc.StandardError.BaseStream.CopyToAsync($log)
function Invoke-ServerRequest([int]$Id, [string]$Method, [hashtable]$Payload) {
    $request = @{ jsonrpc = '2.0'; method = $Method; params = $Payload }
    if ($Id) { $request.id = $Id }
    $proc.StandardInput.WriteLine(($request | ConvertTo-Json -Depth 8 -Compress))
    $proc.StandardInput.Flush()
    if (!$Id) { return }
    do {
        $minutes = if ($Payload.name -in 'txt2img','img2img') { $GenerationTimeoutMinutes } else { 15 }
        $line = $proc.StandardOutput.ReadLineAsync().WaitAsync([TimeSpan]::FromMinutes($minutes)).GetAwaiter().GetResult()
        if (!$line) { throw "Launcher stopped. Check $root/launcher.log" }
        $response = $line | ConvertFrom-Json -Depth 40
    } until ($response.id -eq $Id)
    if ($response.error) { throw $response.error.message }
    if ($response.result.isError) { throw $response.result.content[0].text }
    return $response.result
}
function Invoke-ModelTool([int]$Id, [string]$Name, [hashtable]$Payload = @{}) {
    (Invoke-ServerRequest $Id 'tools/call' @{name = $Name; arguments = $Payload}).structuredContent
}
function Invoke-CheckedGeneration([int]$Id, [string]$Name, [hashtable]$Payload, [int]$ExpectedSide) {
    $result = Invoke-ModelTool $Id $Name $Payload
    if (!$result.images) { throw "$Name returned no images" }
    $output = $result.images[-1]
    if (!$output.path -or !(Test-Path -LiteralPath $output.path -PathType Leaf)) { throw "$Name saved no image" }
    $bitmap = [Drawing.Bitmap]::new($output.path)
    try {
        if ($bitmap.Width -ne $ExpectedSide -or $bitmap.Height -ne $ExpectedSide) {
            throw "Expected $ExpectedSide x $ExpectedSide, got $($bitmap.Width) x $($bitmap.Height) in $($output.path)"
        }
        if ($Lora) {
            # Hash decoded RGB rows only. Prompt metadata alone changes the PNG file hash.
            $bounds = [Drawing.Rectangle]::new(0, 0, $bitmap.Width, $bitmap.Height)
            $bits = $bitmap.LockBits($bounds, 'ReadOnly', 'Format24bppRgb')
            try {
                $rowBytes = 3 * $bits.Width
                $pixels = [byte[]]::new($rowBytes * $bits.Height)
                for ($y = 0; $y -lt $bits.Height; $y++) {
                    $row = [IntPtr]::Add($bits.Scan0, $y * $bits.Stride)
                    [Runtime.InteropServices.Marshal]::Copy($row, $pixels, $y * $rowBytes, $rowBytes)
                }
                $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($pixels))
                $output | Add-Member -NotePropertyMembers @{ Width = $bits.Width; Height = $bits.Height; PixelSHA256 = $hash }
            } finally { $bitmap.UnlockBits($bits) }
        }
    } finally { $bitmap.Dispose() }
    return $output
}
try {
    Write-Host "Check directory $root"
    Invoke-ServerRequest 1 'initialize' @{
        protocolVersion = '2025-06-18'
        capabilities = @{}
        clientInfo = @{name = 'sdv-package-check'; version = '1'}
    } | Out-Null
    Invoke-ServerRequest 0 'notifications/initialized' @{}
    $catalog = Invoke-ModelTool 2 'list_models'
    $entry = $catalog.checkpoints | Where-Object { [IO.Path]::GetFileName($_.path) -eq $model.Name } | Select-Object -First 1
    if (!$entry) { throw "Checkpoint missing from catalog $($model.Name)" }
    $status = Invoke-ModelTool 3 'get_status'
    $engine = $status.engine
    if ($status.dry_run -ne $false -or $engine.dry_run -ne $false -or $engine.cuda -ne $false -or $engine.device -notmatch '^Vulkan\d+') {
        throw "Unexpected backend $($engine | ConvertTo-Json -Compress)"
    }
    if ($Profile -and $Profile -notin $engine.split_models) { throw "Worker does not advertise $Profile" }
    if ($VramBudgetGib -gt 0 -and $engine.vram_budget_gib -ne $VramBudgetGib) {
        throw "Worker did not receive the $VramBudgetGib GiB VRAM budget"
    }
    $parameters = @{
        checkpoint = $entry.name
        prompt = 'Watercolor illustration of a red fox in a sunlit forest among white daisies'
        width = $Side
        height = $Side
        seed = 7025
        return_images = $false
    }
    if ($Steps) { $parameters.steps = $Steps }
    if ($PSBoundParameters.ContainsKey('CfgScale')) { $parameters.cfg_scale = $CfgScale }
    if ($Lora) {
        $parameters.prompt = 'Watercolor painting of a red fox in a field of yellow sunflowers at sunset, blue mountains, warm orange light'
        $parameters.sampler_name = 'Euler'
        $parameters.scheduler = 'Automatic'
        $parameters.model_keyword = $false
    }
    $baseline = $parameters.Clone()
    if ($Lora) {
        if ($LoraPrompt) { $baseline.prompt = $LoraPrompt }
        if ($LoraSteps) { $baseline.steps = $LoraSteps }
        if ($PSBoundParameters.ContainsKey('LoraCfg')) { $baseline.cfg_scale = $LoraCfg }
    }
    $image = Invoke-CheckedGeneration 4 'txt2img' $baseline $Side
    $loaded = (Invoke-ModelTool 5 'list_models').loaded
    if ($loaded.kind -ne $Family) { throw "Expected $Family but loaded $($loaded.kind)" }
    if ([IO.Path]::GetFileName($loaded.path) -ne $model.Name) { throw "Unexpected checkpoint $($loaded.path)" }
    if ($Profile) {
        $slots = switch ($Profile) {
            'flux'       { 'clip_l', 't5xxl', 'vae' }
            'moss_image' { 'llm', 'tokenizer', 'vae' }
            default      { 'llm', 'vae' }
        }
        foreach ($slot in $slots) {
            $actual = $loaded.components.$slot
            if (!$actual) { throw "Missing $slot for $Profile" }
            $expected = if ($Components.ContainsKey($Profile)) { $Components[$Profile].$slot }
            if ($expected -and [IO.Path]::GetFileName($expected) -ne $actual) {
                throw "Expected $slot from $expected but loaded $actual"
            }
        }
    }
    $report = [ordered]@{
        Device = $engine.device
        Cuda = $engine.cuda
        DryRun = $engine.dry_run
        VramMode = $VramMode
        VramBudgetGib = $engine.vram_budget_gib
        VaeTiling = $VaeTiling.IsPresent
        Model = $loaded
        Image = $image
        SHA256 = (Get-FileHash -LiteralPath $image.path -Algorithm SHA256).Hash
    }
    if ($Lora) {
        $edits = for ($i = 0; $i -lt 2; $i++) {
            $edit = $parameters + @{
                init_image = [Convert]::ToBase64String([IO.File]::ReadAllBytes($sources[$i].FullName))
                denoising_strength = $Strength
            }
            Invoke-CheckedGeneration (6 + $i) 'img2img' $edit $Side
        }
        if ($edits[0].PixelSHA256 -eq $edits[1].PixelSHA256) { throw 'Changing the img2img source left all pixels unchanged' }
        $hires = $parameters.Clone()
        $hires.width = $hires.height = 384
        $hires.hires = @{ enabled = $true; scale = 1.5; upscaler = 'Latent'; steps = 3; denoising_strength = 0.5 }
        $enlarged = Invoke-CheckedGeneration 8 'txt2img' $hires 576
        $adapted = $baseline + @{ loras = @(@{ name = $adapter.BaseName; weight = $LoraWeight }) }
        $withLora = Invoke-CheckedGeneration 9 'txt2img' $adapted $Side
        if ($image.PixelSHA256 -eq $withLora.PixelSHA256) { throw 'Enabling the LoRA left all pixels unchanged' }
        $report.Features = [ordered]@{
            InitImage = $sources[0].FullName
            SecondInitImage = $sources[1].FullName
            Strength = $Strength
            Img2Img = $edits[0]
            SecondImg2Img = $edits[1]
            Hires = $enlarged
            LoraPath = $adapter.FullName
            LoraWeight = $LoraWeight
            Lora = $withLora
        }
    }
    $report = $report | ConvertTo-Json -Depth 6
    $report | Set-Content -LiteralPath (Join-Path $root 'result.json') -Encoding utf8NoBOM
    $report
} finally {
    $proc.StandardInput.Close()
    if (!$proc.WaitForExit(30000)) { $proc.Kill($true) }
    try { $copy.GetAwaiter().GetResult() | Out-Null } finally { $log.Dispose(); $proc.Dispose() }
}

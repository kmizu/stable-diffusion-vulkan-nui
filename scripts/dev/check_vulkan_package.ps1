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
    [ValidateRange(1,180)][int]$GenerationTimeoutMinutes = 15
)
# Exercise the extracted launcher's public stdio protocol with a fresh, isolated app home.
$ErrorActionPreference = 'Stop'
$exe = Get-Item -LiteralPath $Executable
$model = Get-Item -LiteralPath $Checkpoint
$root = [IO.Path]::GetFullPath((Join-Path $OutputRoot ([Guid]::NewGuid().ToString('N'))))
[IO.Directory]::CreateDirectory((Join-Path $root 'config')) | Out-Null
$settings = @{
    model_dirs = @{ checkpoints = @($model.DirectoryName) }
    vram_mode = $VramMode
    vulkan_vram_budget_gib = $VramBudgetGib
    vae_tiling = $VaeTiling.IsPresent
    vulkan_components = $Components
}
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
        $minutes = if ($Payload.name -eq 'txt2img') { $GenerationTimeoutMinutes } else { 15 }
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
    $image = (Invoke-ModelTool 4 'txt2img' $parameters).images[0]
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
    if (!$image.path -or !(Test-Path -LiteralPath $image.path -PathType Leaf)) { throw 'No image saved' }
    $bitmap = [Drawing.Image]::FromFile($image.path)
    try {
        if ($bitmap.Width -ne $Side -or $bitmap.Height -ne $Side) { throw 'Wrong output dimensions' }
    } finally { $bitmap.Dispose() }
    $report = [pscustomobject]@{
        Device = $engine.device
        Cuda = $engine.cuda
        DryRun = $engine.dry_run
        VramMode = $VramMode
        VramBudgetGib = $engine.vram_budget_gib
        VaeTiling = $VaeTiling.IsPresent
        Model = $loaded
        Image = $image
        SHA256 = (Get-FileHash -LiteralPath $image.path -Algorithm SHA256).Hash
    } | ConvertTo-Json -Depth 6
    $report | Set-Content -LiteralPath (Join-Path $root 'result.json') -Encoding utf8NoBOM
    $report
} finally {
    $proc.StandardInput.Close()
    if (!$proc.WaitForExit(30000)) { $proc.Kill($true) }
    try { $copy.GetAwaiter().GetResult() | Out-Null } finally { $log.Dispose(); $proc.Dispose() }
}

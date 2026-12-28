#requires -Version 7.2
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$Checkpoint,
    [Parameter(Mandatory)][string]$Family,
    [ValidateRange(256,2048)][int]$Side = 512,
    [ValidateRange(1,150)][int]$Steps,
    [hashtable]$Components = @{},
    [string]$OutputRoot = (Join-Path $PSScriptRoot '../../outputs/vulkan-package-checks')
)
# Exercise the extracted launcher's public stdio protocol with a fresh, isolated app home.
$ErrorActionPreference = 'Stop'
$exe = Get-Item -LiteralPath $Executable
$model = Get-Item -LiteralPath $Checkpoint
$root = [IO.Path]::GetFullPath((Join-Path $OutputRoot ([Guid]::NewGuid().ToString('N'))))
[IO.Directory]::CreateDirectory((Join-Path $root 'config')) | Out-Null
$settings = @{
    model_dirs = @{ checkpoints = @($model.DirectoryName) }
    vram_mode = 'auto'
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
$log = [IO.File]::Create((Join-Path $root 'launcher.log'))
$copy = $proc.StandardError.BaseStream.CopyToAsync($log)
function Invoke-ServerRequest([int]$Id, [string]$Method, [hashtable]$Payload) {
    $request = @{ jsonrpc = '2.0'; method = $Method; params = $Payload }
    if ($Id) { $request.id = $Id }
    $proc.StandardInput.WriteLine(($request | ConvertTo-Json -Depth 8 -Compress))
    $proc.StandardInput.Flush()
    if (!$Id) { return }
    do {
        $line = $proc.StandardOutput.ReadLineAsync().WaitAsync([TimeSpan]::FromMinutes(15)).GetAwaiter().GetResult()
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
    $engine = (Invoke-ModelTool 3 'get_status').engine
    if ($engine.cuda -ne $false -or $engine.device -notmatch '^Vulkan\d+' -or 'anima' -notin $engine.split_models) {
        throw "Unexpected backend $($engine | ConvertTo-Json -Compress)"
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
    if (!$image.path -or !(Test-Path -LiteralPath $image.path -PathType Leaf)) { throw 'No image saved' }
    $bitmap = [Drawing.Image]::FromFile($image.path)
    try {
        if ($bitmap.Width -ne $Side -or $bitmap.Height -ne $Side) { throw 'Wrong output dimensions' }
    } finally { $bitmap.Dispose() }
    [pscustomobject]@{ Device = $engine.device; Model = $loaded; Image = $image } | ConvertTo-Json -Depth 6
} finally {
    $proc.StandardInput.Close()
    if (!$proc.WaitForExit(30000)) { $proc.Kill($true) }
    try { $copy.GetAwaiter().GetResult() | Out-Null } finally { $log.Dispose(); $proc.Dispose() }
}

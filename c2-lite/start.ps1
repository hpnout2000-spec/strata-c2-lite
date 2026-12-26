<#
Starts Contour C2-Lite: an OpenAI- and Anthropic-compatible server and a chat page on http://127.0.0.1:8093 (this PC only, no key).

  powershell -ExecutionPolicy Bypass -File .\start.ps1
  powershell -ExecutionPolicy Bypass -File .\stop.ps1

  -Effort low|high|max    how long the model thinks (its own default is high)
  -Port N                 another port
  -Context N              another context, prompt and answer together (at most 262144)
  -Model PATH             another file than the one given to setup.ps1, for this start
  -Ablate PATH            runtime ablation vector file (.ablate / refusal-direction.bin), for this start only (never saved to config.json)
  -AblateScale VALUES     ablation scale (single float or comma-separated per-rank floats, e.g. 1.75 or 1.75,0.8)
  -AblateLayers SPEC      0-based blk.N layer list/range (e.g. 0-39, 8-35, 19,22,25)
  -AblateMode MODE        auto (default), delta (Maya-compatible), or stream
  -Vision PATH            Pixtral vision encoder (.gguf mmproj or .strata Vision pack)
  -VisionMode MODE        auto (default: dynamic GPU on <22 GiB, resident GPU on >=22 GiB), dynamic, gpu, or cpu
  -Set NCX_X=1,NCX_Y=0    environment variables of the engine, for this start (list: HOW-IT-WORKS.md)
  -Wait N                 seconds to wait for the model (default 1800; a server that stops is noticed at once)

Permanent settings: config.json. The model takes almost all of 32 GB of RAM: close the browser and the games first.
#>
param(
    [ValidateSet('', 'low', 'high', 'max')][string]$Effort = '',
    [int]$Port = 0,
    [int]$Context = 0,
    [string]$Model = '',
    [string]$Ablate = '',
    [string]$AblateScale = '',
    [string]$AblateLayers = '',
    [ValidateSet('', 'auto', 'delta', 'stream')][string]$AblateMode = '',
    [string]$Vision = '',
    [ValidateSet('', 'auto', 'dynamic', 'gpu', 'cpu')][string]$VisionMode = '',
    [string[]]$Set = @(),
    [int]$Wait = 1800
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
$server = Join-Path $Here '..\terminal\serve\server.py'
$serverLog = Join-Path $Data 'server.log'
$engineLog = Join-Path $Data 'engine.log'
$stop = "powershell -ExecutionPolicy Bypass -File `"$Here\stop.ps1`""

# --- Can it start?
if (-not $Model -and (Test-Path -LiteralPath $LocalFile)) { $Model = (Read-Json $LocalFile).model }
if (-not $Model -or -not (Test-Path -LiteralPath $VenvPython) -or -not (Test-Path -LiteralPath (Join-Path $Tokenizer 'tokenizer.json'))) { Write-Output 'Run setup.ps1 first (see README.md).'; exit 1 }
foreach ($f in @($Model, $Engine, $server) + @($CudaDlls | ForEach-Object { Join-Path $EngineDir $_ })) { if (-not (Test-Path -LiteralPath $f)) { Write-Output "Missing file: $f. Run setup.ps1 again."; exit 1 } }
if (Get-OurProcess) { Write-Output "Already running. To stop it: $stop"; exit 1 }

$cfg = Read-Json (Join-Path $Here 'config.json')
if ($Port -le 0) { $Port = $cfg.port }
if ($Context -le 0) { $Context = $cfg.context }
if ($Context -gt 262144) { Write-Output 'The context goes up to 262144 tokens.'; exit 1 }
if (-not $Effort) { $Effort = "$($cfg.reasoning_effort)" }
$taken = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($taken) { Write-Output "Port $Port is taken by $((Get-Process -Id $taken.OwningProcess -ErrorAction SilentlyContinue).ProcessName) (process $($taken.OwningProcess)). Choose another one: -Port N"; exit 1 }

# --- The server config of this start
$variables = [ordered]@{ NCX_PROFILE = (Join-Path $Here 'experts.profile') }
foreach ($p in $cfg.engine_env.PSObject.Properties) { $variables[$p.Name] = "$($p.Value)" }
foreach ($s in ($Set | ForEach-Object { $_ -split '[,;\s]+(?=NCX_)' } | Where-Object { $_ })) {
    if ($s -notmatch '^(NCX_[A-Z0-9_]+)=(.*)$') { Write-Output "Not understood: '$s'. Expected: NCX_NAME=value"; exit 1 }
    $variables[$Matches[1]] = $Matches[2].Trim()
}
$run = [ordered]@{
    arch = 'nemochonk'; family = 'nemochonk'; backend = 'cuda'; exe = $Engine; cwd = $EngineDir; log = $engineLog; model = $Model; tokenizer = $Tokenizer
    host = '127.0.0.1'; port = $Port; ctx = $Context; max_tokens = $cfg.max_tokens
}
foreach ($p in $cfg.server.PSObject.Properties) { $run[$p.Name] = $p.Value }
if ($Effort) { $run.reasoning_effort = $Effort }
$run.env = $variables
$ablateArgs = @()
if ($Ablate) {
    if (-not (Test-Path -LiteralPath $Ablate -PathType Leaf)) { Write-Output "Missing ablation file: $Ablate"; exit 1 }
    $Ablate = (Resolve-Path -LiteralPath $Ablate).ProviderPath
    $ablateArgs += @('--ablate', $Ablate)
    if ($AblateScale)  { $ablateArgs += @('--ablate-scale', $AblateScale) }
    if ($AblateLayers) { $ablateArgs += @('--ablate-layers', $AblateLayers) }
    if ($AblateMode)   { $ablateArgs += @('--ablate-mode', $AblateMode) }
}
$visionArgs = @()
if ($Vision) {
    if (-not (Test-Path -LiteralPath $Vision -PathType Leaf)) { Write-Output "Missing vision file: $Vision"; exit 1 }
    $Vision = (Resolve-Path -LiteralPath $Vision).ProviderPath
    $visionArgs += @('--vision', $Vision)
    if ($VisionMode) { $visionArgs += @('--vision-mode', $VisionMode) }
}
$run.args = @('--model', $Model, '--ctx', "$Context", '--max-ctx', "$Context") + @($cfg.engine_args) + $ablateArgs + $visionArgs
New-Item -ItemType Directory -Force $Data | Out-Null
Write-Json $RunFile $run
$saved = Join-Path $Data 'run.shared-settings.json'          # settings changed from the web page of an earlier run: config.json decides
if (Test-Path -LiteralPath $saved) { Remove-Item -LiteralPath $saved -Confirm:$false }
foreach ($l in $serverLog, $engineLog) { if (Test-Path -LiteralPath $l) { Move-Item -LiteralPath $l "$l.previous" -Force } }

$before = Get-CardMiB
$ram = Get-FreeRamGiB
Write-Json $StateFile @{ card_before = $before; port = $Port }
if ($before -gt 900) { Write-Output "WARNING: other programs already use $before MiB of the card. The model takes what is left and gets slower. Close the browser and the games for full speed." }
if ($ram -lt 22) { Write-Output "WARNING: $ram GiB of RAM free. Below about 22, part of the model stays on the disk and everything is slower." }

# --- Start, through cmd so that the server does not hold on to the output of whoever called this script
$keep = @{ LOCALAPPDATA = $env:LOCALAPPDATA }
foreach ($v in Get-ChildItem Env:NCX_*) { $keep[$v.Name] = $v.Value; Remove-Item "Env:$($v.Name)" }          # only the config and -Set count
$env:LOCALAPPDATA = $Data          # the server keeps its files here, away from an installed Strata
$begin = Get-Date
try {
    $command = "`"$VenvPython`" -X utf8 -I -B `"$server`" --engine strata --config `"$RunFile`" --host 127.0.0.1 --port $Port --no-api-key --offline > `"$serverLog`" 2>&1"
    $p = Start-Process $env:ComSpec -ArgumentList "/d /s /c `"$command`"" -WindowStyle Hidden -WorkingDirectory $Here -PassThru
}
finally { foreach ($n in $keep.Keys) { Set-Item "Env:$n" $keep[$n] } }
Write-Output 'Loading (20 to 60 seconds)...'
$url = "http://127.0.0.1:$Port"
$ready = $false
while (-not $ready -and -not $p.HasExited -and ((Get-Date) - $begin).TotalSeconds -lt $Wait) {
    Start-Sleep -Seconds 1
    $ready = Test-Loaded $Port
}
$took = [int]((Get-Date) - $begin).TotalSeconds
if (-not $ready) {
    Write-Output $(if ($p.HasExited) { "The server stopped while loading ($took s):" } else { "Not ready after $Wait s:" })
    foreach ($l in @($serverLog, 12), @($engineLog, 20)) { if (Test-Path -LiteralPath $l[0]) { Write-Output "--- $($l[0])"; Get-Content -LiteralPath $l[0] -Tail $l[1] -Encoding UTF8 } }
    $null = & (Join-Path $Here 'stop.ps1')
    exit 1
}
Write-Output "Ready in $took s. Chat page: $url   API: $url/v1   model: $($cfg.server.model_name)   context: $Context"
Write-Output "Card: $(Get-CardMiB) MiB in use ($before before). RAM free: $(Get-FreeRamGiB) GiB ($ram before)."
Write-Output "Logs: $serverLog, $engineLog"
Write-Output "Stop: $stop"
exit 0

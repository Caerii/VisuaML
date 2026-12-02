param(
    [Parameter(Mandatory)] [string] $PrismDirectory,
    [string] $StudioDirectory = (Join-Path $env:USERPROFILE '.lmstudio'),
    [string] $StockVersion = '2.84.0'
)

$ErrorActionPreference = 'Stop'
$engines = Join-Path $StudioDirectory 'extensions/backends'
$stockName = 'llama.cpp-win-x86_64-nvidia-cuda12-avx2'
$name = 'llama.cpp-visuaml-prism-win-x86_64-nvidia-cuda12-avx2'
$stock = Join-Path $engines "$stockName-$StockVersion"
$target = Join-Path $engines "$name-$StockVersion"
if (Test-Path -LiteralPath $target) { throw "The local Prism extension already exists: $target" }
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
$upstream = Join-Path $PrismDirectory 'llama-server.exe'

if (Test-Path -LiteralPath $target) { throw "A runtime already exists at $target." }
foreach ($path in @($compiler, $upstream, (Join-Path $stock 'backend-manifest.json'))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file missing: $path" }
}
if (!(Test-Path -LiteralPath (Join-Path $PrismDirectory 'cudart64_12.dll'))) {
    throw 'Extract the official CUDA 12.4 runtime DLL archive into the same directory as the Prism executable.'
}
$versionOutput = (& $upstream --version 2>&1 | Out-String).Trim()
if ($LASTEXITCODE) { throw 'Prism executable failed its version check.' }

# Build off to the side so LM Studio cannot see a partial engine.
$staging = Join-Path $engines ('.visuaml-prism-' + [Guid]::NewGuid())
Copy-Item -LiteralPath $stock -Destination $staging -Recurse
$engine = Join-Path $staging 'prism'
New-Item -ItemType Directory -Path $engine | Out-Null
Get-ChildItem -LiteralPath $PrismDirectory -Filter '*.dll' -File | Copy-Item -Destination $engine
Copy-Item -LiteralPath $upstream -Destination (Join-Path $engine 'llama-server-prism.exe')
$launcher = Join-Path $engine 'llama-server.exe'
& $compiler /nologo /platform:x64 "/out:$launcher" (Join-Path $PSScriptRoot 'prism_lms_compat.cs')
if ($LASTEXITCODE) { throw "Adapter compilation failed. Staging path: $staging" }
& $launcher --mlock --no-direct-io --version
if ($LASTEXITCODE) { throw "Adapter did not start Prism. Staging path: $staging" }

$manifest = Join-Path $staging 'backend-manifest.json'
$info = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
if ($info.engine_protocol_server.runtime_kind -ne 'llama-server') {
    throw "Stock pack does not expose the llama-server protocol. Staging path: $staging"
}
$info.name = $name
$info.engine_protocol_server.executable_relative_path = 'prism/llama-server.exe'
[IO.File]::WriteAllText($manifest, ($info | ConvertTo-Json -Depth 15))
$display = '[["en",{"langKey":"en","displayName":"VisuaML Prism CUDA 12 (local)","description":"Local Prism llama.cpp engine using the installed LM Studio CUDA 12 protocol pack."}]]'
[IO.File]::WriteAllText((Join-Path $staging 'display-data.json'),$display)
Move-Item -LiteralPath $staging -Destination $target
Write-Output "$name@$StockVersion"
Write-Output $versionOutput

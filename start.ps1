<#
.SYNOPSIS
    Boots the entire Purity system: XAMPP MySQL (+ optional Apache/phpMyAdmin),
    Flask ML Backend API, and React (Vite) Frontend.

.DESCRIPTION
    Starts each service in order, verifies readiness (TCP port & HTTP health checks),
    streams live backend/frontend logs, and cleanly shuts down every service it
    started when you press Ctrl+C.

.PARAMETER WithApache
    Also start XAMPP Apache so phpMyAdmin (http://localhost/phpmyadmin) is available.

.PARAMETER OpenBrowser
    Open the React frontend in your default web browser once all services are ready.

.PARAMETER XamppPath
    Custom path to your XAMPP installation (defaults to $env:XAMPP_HOME, D:\Xampp, or C:\xampp).

.EXAMPLE
    .\start.ps1
    .\start.ps1 -WithApache -OpenBrowser
#>
[CmdletBinding()]
param(
    [switch]$WithApache,
    [switch]$OpenBrowser,
    [string]$XamppPath = "",
    [int]$AutoStopAfterSeconds = 0
)

$ErrorActionPreference = "Stop"

# ---------------------------------------------------------------------------
# Paths & Environment Configuration
# ---------------------------------------------------------------------------
$ProjectRoot = $PSScriptRoot
$BackendDir  = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$VenvPython  = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$BackendRun  = Join-Path $BackendDir "run.py"
$LogDir      = Join-Path $ProjectRoot "logs"

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

function Load-DotEnv {
    param([string]$EnvFile)
    $vars = @{}
    if (Test-Path $EnvFile) {
        foreach ($line in Get-Content $EnvFile) {
            $trimmed = $line.Trim()
            if (-not $trimmed -or $trimmed.StartsWith("#")) { continue }
            $idx = $trimmed.IndexOf("=")
            if ($idx -gt 0) {
                $k = $trimmed.Substring(0, $idx).Trim()
                $v = $trimmed.Substring($idx + 1).Trim().Trim('"').Trim("'")
                $vars[$k] = $v
            }
        }
    }
    return $vars
}

function Get-ConfigValue {
    param(
        [hashtable]$EnvMap,
        [string]$Key,
        [string]$Default
    )
    $fromProcess = [Environment]::GetEnvironmentVariable($Key)
    if ($null -ne $fromProcess -and $fromProcess -ne "") { return $fromProcess }
    if ($EnvMap.ContainsKey($Key) -and $EnvMap[$Key] -ne "") { return $EnvMap[$Key] }
    return $Default
}

$backendEnv  = Load-DotEnv (Join-Path $BackendDir ".env")
$DbHost      = Get-ConfigValue $backendEnv "DB_HOST" "localhost"
$DbPort      = [int](Get-ConfigValue $backendEnv "DB_PORT" "3306")
$DbUser      = Get-ConfigValue $backendEnv "DB_USER" "root"
$DbPassword  = Get-ConfigValue $backendEnv "DB_PASSWORD" ""
$DbName      = Get-ConfigValue $backendEnv "DB_NAME" "purity_db"
$BackendPort = [int](Get-ConfigValue $backendEnv "FLASK_RUN_PORT" "5000")
$FrontendPort = 5173
$ApachePort   = 80

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
function Write-Step   { param([string]$Msg) Write-Host "`n==> $Msg" -ForegroundColor Cyan }
function Write-Ok     { param([string]$Msg) Write-Host "    [OK] $Msg" -ForegroundColor Green }
function Write-Warn   { param([string]$Msg) Write-Host "    [WARN] $Msg" -ForegroundColor Yellow }
function Write-Fail   { param([string]$Msg) Write-Host "    [ERROR] $Msg" -ForegroundColor Red }

function Test-TcpPortSingle {
    param([string]$TargetHost, [int]$Port, [int]$TimeoutMs = 400)
    $client = $null
    try {
        $ipAddr = $null
        if ([System.Net.IPAddress]::TryParse($TargetHost, [ref]$ipAddr)) {
            $client = New-Object System.Net.Sockets.TcpClient($ipAddr.AddressFamily)
        } else {
            $client = New-Object System.Net.Sockets.TcpClient
        }
        $iar = $client.BeginConnect($TargetHost, $Port, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne($TimeoutMs, $false)) {
            $client.EndConnect($iar) | Out-Null
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        if ($client) { $client.Dispose() }
    }
}

function Test-TcpPort {
    param([string]$TargetHost = "localhost", [int]$Port, [int]$TimeoutMs = 400)
    if ($TargetHost -in @("localhost", "127.0.0.1", "::1")) {
        if (Test-TcpPortSingle -TargetHost "127.0.0.1" -Port $Port -TimeoutMs $TimeoutMs) { return $true }
        if (Test-TcpPortSingle -TargetHost "::1" -Port $Port -TimeoutMs $TimeoutMs) { return $true }
        return $false
    }
    return (Test-TcpPortSingle -TargetHost $TargetHost -Port $Port -TimeoutMs $TimeoutMs)
}

function Wait-TcpPort {
    param(
        [string]$TargetHost = "localhost",
        [int]$Port,
        [int]$TimeoutSeconds = 20,
        [System.Diagnostics.Process]$Process = $null
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) { return $false }
        if (Test-TcpPort -TargetHost $TargetHost -Port $Port) { return $true }
        Start-Sleep -Milliseconds 350
    }
    return $false
}

function Resolve-XamppDir {
    param([string]$Override)
    $candidates = @()
    if ($Override) { $candidates += $Override }
    if ($env:XAMPP_HOME) { $candidates += $env:XAMPP_HOME }
    $candidates += @("D:\Xampp", "C:\xampp", "D:\xampp", "C:\Xampp")

    foreach ($dir in $candidates) {
        if ($dir -and (Test-Path (Join-Path $dir "mysql\bin\mysqld.exe"))) {
            return $dir
        }
    }
    return $null
}

function Stop-ProcessTree {
    param([int]$ProcessId)
    if ($ProcessId -le 0) { return }
    try {
        $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
        if ($proc) {
            & taskkill.exe /PID $ProcessId /T /F 2>&1 | Out-Null
        }
    } catch {
        # Already exited
    }
}

function Show-LogTail {
    param([string[]]$Paths, [int]$Lines = 25)
    foreach ($p in $Paths) {
        if (Test-Path $p) {
            $content = Get-Content -Path $p -Tail $Lines -ErrorAction SilentlyContinue
            if ($content) {
                Write-Host "    --- Last lines of $(Split-Path $p -Leaf) ---" -ForegroundColor DarkYellow
                $content | ForEach-Object { Write-Host "    $_" -ForegroundColor DarkGray }
            }
        }
    }
}

# Track only the processes started by THIS script so we never kill pre-existing services
$StartedMySqlProc    = $null
$StartedApacheProc   = $null
$StartedBackendProc  = $null
$StartedFrontendProc = $null
$ResolvedXampp       = Resolve-XamppDir -Override $XamppPath

$MySqlOutLog    = Join-Path $LogDir "mysql.out.log"
$MySqlErrLog    = Join-Path $LogDir "mysql.err.log"
$ApacheOutLog   = Join-Path $LogDir "apache.out.log"
$ApacheErrLog   = Join-Path $LogDir "apache.err.log"
$BackendOutLog  = Join-Path $LogDir "backend.out.log"
$BackendErrLog  = Join-Path $LogDir "backend.err.log"
$FrontendOutLog = Join-Path $LogDir "frontend.out.log"
$FrontendErrLog = Join-Path $LogDir "frontend.err.log"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Purity System Launcher (MySQL + Flask API + React Vite)"   -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

try {
    # -----------------------------------------------------------------------
    # 1. Preflight Checks
    # -----------------------------------------------------------------------
    Write-Step "Running preflight checks..."

    if (-not (Test-Path $VenvPython)) {
        throw "Python virtual environment not found at '$VenvPython'. Create it and run 'pip install -r requirements.txt'."
    }
    Write-Ok "Python venv found: $VenvPython"

    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        throw "npm was not found in PATH. Install Node.js to run the frontend."
    }
    if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
        Write-Warn "frontend/node_modules missing - running 'npm install'..."
        & npm --prefix $FrontendDir install
        if ($LASTEXITCODE -ne 0) { throw "npm install failed." }
    }
    Write-Ok "Frontend dependencies ready"

    # -----------------------------------------------------------------------
    # 2. MySQL Database (XAMPP)
    # -----------------------------------------------------------------------
    Write-Step "Checking MySQL database ($($DbHost):$DbPort)..."

    $tcpCheckHost = if ($DbHost -eq "localhost") { "127.0.0.1" } else { $DbHost }
    if (Test-TcpPort -TargetHost $tcpCheckHost -Port $DbPort) {
        Write-Ok "MySQL is already running on $($DbHost):$DbPort (reusing existing instance)"
    } elseif ($DbHost -notin @("localhost", "127.0.0.1")) {
        Write-Warn "Remote MySQL host '$($DbHost):$DbPort' is unreachable. Backend will start in offline-resilient mode."
    } elseif ($ResolvedXampp) {
        $mysqldExe = Join-Path $ResolvedXampp "mysql\bin\mysqld.exe"
        $myIni     = Join-Path $ResolvedXampp "mysql\bin\my.ini"
        Write-Host "    Starting XAMPP MySQL from $ResolvedXampp..." -ForegroundColor Gray

        $StartedMySqlProc = Start-Process -FilePath $mysqldExe `
            -ArgumentList "--defaults-file=`"$myIni`" --standalone" `
            -WorkingDirectory $ResolvedXampp `
            -WindowStyle Hidden `
            -RedirectStandardOutput $MySqlOutLog `
            -RedirectStandardError $MySqlErrLog `
            -PassThru

        if (Wait-TcpPort -TargetHost "127.0.0.1" -Port $DbPort -TimeoutSeconds 20 -Process $StartedMySqlProc) {
            Write-Ok "XAMPP MySQL started (PID $($StartedMySqlProc.Id)) on port $DbPort"
        } else {
            Write-Warn "XAMPP MySQL did not open port $DbPort within 20s. Backend will still boot (history_saved: false)."
            Show-LogTail -Paths @($MySqlErrLog, $MySqlOutLog)
        }
    } else {
        Write-Warn "XAMPP not found (checked D:\Xampp, C:\xampp). Start MySQL manually if you need history persistence."
    }

    # -----------------------------------------------------------------------
    # 2b. Optional XAMPP Apache (for phpMyAdmin)
    # -----------------------------------------------------------------------
    if ($WithApache) {
        Write-Step "Checking XAMPP Apache (port $ApachePort for phpMyAdmin)..."
        if (Test-TcpPort -TargetHost "127.0.0.1" -Port $ApachePort) {
            Write-Ok "Apache is already running on port $ApachePort"
        } elseif ($ResolvedXampp -and (Test-Path (Join-Path $ResolvedXampp "apache\bin\httpd.exe"))) {
            $httpdExe = Join-Path $ResolvedXampp "apache\bin\httpd.exe"
            $StartedApacheProc = Start-Process -FilePath $httpdExe `
                -WorkingDirectory $ResolvedXampp `
                -WindowStyle Hidden `
                -RedirectStandardOutput $ApacheOutLog `
                -RedirectStandardError $ApacheErrLog `
                -PassThru

            if (Wait-TcpPort -TargetHost "127.0.0.1" -Port $ApachePort -TimeoutSeconds 15 -Process $StartedApacheProc) {
                Write-Ok "XAMPP Apache started (PID $($StartedApacheProc.Id)) -> http://localhost/phpmyadmin"
            } else {
                Write-Warn "Apache did not open port $ApachePort within 15s."
                Show-LogTail -Paths @($ApacheErrLog, $ApacheOutLog)
            }
        } else {
            Write-Warn "XAMPP Apache executable not found; skipping phpMyAdmin."
        }
    }

    # -----------------------------------------------------------------------
    # 3. Flask ML Backend API
    # -----------------------------------------------------------------------
    Write-Step "Starting Flask ML Backend API (port $BackendPort)..."

    $healthUrl = "http://127.0.0.1:$BackendPort/api/health"
    if (Test-TcpPort -TargetHost "localhost" -Port $BackendPort) {
        Write-Ok "Backend is already listening on port $BackendPort (reusing existing instance)"
        try {
            $healthData = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 3 -ErrorAction Stop
            if ($healthData.database -and $healthData.database.connected) {
                Write-Ok "Database connected: $($healthData.database.database) ($($healthData.database.database_type))"
            } else {
                Write-Warn "Backend running, but database is offline (predictions still work with history_saved=false)"
            }
        } catch {
            Write-Warn "Port $BackendPort is open, but $healthUrl did not return a health response."
        }
    } else {
        $env:PYTHONUNBUFFERED = "1"
        $StartedBackendProc = Start-Process -FilePath $VenvPython `
            -ArgumentList "`"$BackendRun`"" `
            -WorkingDirectory $ProjectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput $BackendOutLog `
            -RedirectStandardError $BackendErrLog `
            -PassThru

        Write-Host "    Loading ML models & auto-initializing MySQL schema..." -ForegroundColor Gray
        $backendReady = $false
        $deadline = (Get-Date).AddSeconds(45)
        $healthData = $null

        while ((Get-Date) -lt $deadline) {
            if ($StartedBackendProc.HasExited) {
                Write-Fail "Backend process exited unexpectedly (exit code $($StartedBackendProc.ExitCode))."
                Show-LogTail -Paths @($BackendErrLog, $BackendOutLog)
                throw "Flask backend failed to start."
            }
            try {
                $healthData = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 -ErrorAction Stop
                $backendReady = $true
                break
            } catch {
                Start-Sleep -Milliseconds 400
            }
        }

        if (-not $backendReady) {
            Write-Fail "Backend did not respond at $healthUrl within 45s."
            Show-LogTail -Paths @($BackendErrLog, $BackendOutLog)
            throw "Flask backend timed out during startup."
        }

        Write-Ok "Flask API healthy (PID $($StartedBackendProc.Id)) -> http://localhost:$BackendPort"
        if ($healthData.database -and $healthData.database.connected) {
            Write-Ok "Database connected: $($healthData.database.database) ($($healthData.database.database_type))"
        } else {
            Write-Warn "Backend running, but database is offline (predictions still work with history_saved=false)"
        }
    }

    # -----------------------------------------------------------------------
    # 4. React (Vite) Frontend
    # -----------------------------------------------------------------------
    Write-Step "Starting React (Vite) Frontend (port $FrontendPort)..."

    if (Test-TcpPort -TargetHost "127.0.0.1" -Port $FrontendPort) {
        Write-Ok "Frontend is already listening on port $FrontendPort (reusing existing instance)"
    } else {
        $StartedFrontendProc = Start-Process -FilePath "cmd.exe" `
            -ArgumentList "/c npm --prefix `"$FrontendDir`" run dev -- --port $FrontendPort" `
            -WorkingDirectory $ProjectRoot `
            -WindowStyle Hidden `
            -RedirectStandardOutput $FrontendOutLog `
            -RedirectStandardError $FrontendErrLog `
            -PassThru

        if (Wait-TcpPort -TargetHost "127.0.0.1" -Port $FrontendPort -TimeoutSeconds 25 -Process $StartedFrontendProc) {
            Write-Ok "Vite frontend ready (PID $($StartedFrontendProc.Id)) -> http://localhost:$FrontendPort"
        } else {
            Write-Fail "Frontend did not open port $FrontendPort within 25s."
            Show-LogTail -Paths @($FrontendErrLog, $FrontendOutLog)
            throw "Vite frontend failed to start."
        }
    }

    # -----------------------------------------------------------------------
    # 5. Ready Banner & Live Log Streaming
    # -----------------------------------------------------------------------
    $anyStarted = ($null -ne $StartedMySqlProc) -or ($null -ne $StartedApacheProc) -or ($null -ne $StartedBackendProc) -or ($null -ne $StartedFrontendProc)

    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  Purity System is UP and RUNNING"                            -ForegroundColor Green
    Write-Host "------------------------------------------------------------" -ForegroundColor Green
    Write-Host "  Frontend : http://localhost:$FrontendPort"                 -ForegroundColor White
    Write-Host "  Backend  : http://localhost:$BackendPort/api/health"       -ForegroundColor White
    Write-Host "  Database : MySQL ($DbName @ $($DbHost):$DbPort)"           -ForegroundColor White
    if ($WithApache) {
        Write-Host "  phpMyAdmin: http://localhost/phpmyadmin"               -ForegroundColor White
    }
    Write-Host "  Logs     : $LogDir"                                        -ForegroundColor Gray
    Write-Host "------------------------------------------------------------" -ForegroundColor Green
    if ($anyStarted) {
        Write-Host "  Press Ctrl+C to stop all services started by this script." -ForegroundColor Yellow
    } else {
        Write-Host "  All services were already running (no new processes started)." -ForegroundColor Yellow
    }
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host ""

    if ($OpenBrowser) {
        Start-Process "http://localhost:$FrontendPort"
    }

    if (-not $anyStarted) {
        return
    }

    # Stream new lines from backend and frontend logs until Ctrl+C
    $logCursors = @{}
    $watchedLogs = @(
        @{ Path = $BackendOutLog;  Tag = "[BACKEND]";  Color = "Cyan" },
        @{ Path = $BackendErrLog;  Tag = "[BACKEND]";  Color = "DarkCyan" },
        @{ Path = $FrontendOutLog; Tag = "[FRONTEND]"; Color = "Magenta" },
        @{ Path = $FrontendErrLog; Tag = "[FRONTEND]"; Color = "DarkMagenta" }
    )
    foreach ($item in $watchedLogs) {
        if (Test-Path $item.Path) {
            $logCursors[$item.Path] = (Get-Item $item.Path).Length
        } else {
            $logCursors[$item.Path] = 0L
        }
    }

    $stopDeadline = if ($AutoStopAfterSeconds -gt 0) { (Get-Date).AddSeconds($AutoStopAfterSeconds) } else { $null }

    while ($true) {
        if ($stopDeadline -and (Get-Date) -ge $stopDeadline) {
            Write-Host "`nAutoStopAfterSeconds ($AutoStopAfterSeconds s) elapsed. Shutting down..." -ForegroundColor Yellow
            break
        }

        foreach ($item in $watchedLogs) {
            $p = $item.Path
            if (Test-Path $p) {
                $len = (Get-Item $p).Length
                $pos = $logCursors[$p]
                if ($len -gt $pos) {
                    $fs = [System.IO.File]::Open($p, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
                    try {
                        $null = $fs.Seek($pos, [System.IO.SeekOrigin]::Begin)
                        $sr = New-Object System.IO.StreamReader($fs)
                        while (-not $sr.EndOfStream) {
                            $line = $sr.ReadLine()
                            if ($null -ne $line -and $line.Trim() -ne "") {
                                Write-Host "$($item.Tag) $line" -ForegroundColor $item.Color
                            }
                        }
                        $logCursors[$p] = $fs.Position
                    } finally {
                        $fs.Dispose()
                    }
                }
            }
        }

        if ($StartedBackendProc -and $StartedBackendProc.HasExited) {
            Write-Fail "Backend process exited unexpectedly (code $($StartedBackendProc.ExitCode))."
            break
        }
        if ($StartedFrontendProc -and $StartedFrontendProc.HasExited) {
            Write-Fail "Frontend process exited unexpectedly (code $($StartedFrontendProc.ExitCode))."
            break
        }

        Start-Sleep -Milliseconds 300
    }
} finally {
    if ($StartedFrontendProc -or $StartedBackendProc -or $StartedApacheProc -or $StartedMySqlProc) {
        Write-Step "Shutting down services started by this launcher..."

        if ($StartedFrontendProc) {
            Stop-ProcessTree -ProcessId $StartedFrontendProc.Id
            Write-Ok "Frontend stopped"
        }

        if ($StartedBackendProc) {
            Stop-ProcessTree -ProcessId $StartedBackendProc.Id
            Write-Ok "Backend stopped"
        }

        if ($StartedApacheProc) {
            Stop-ProcessTree -ProcessId $StartedApacheProc.Id
            Write-Ok "XAMPP Apache stopped"
        }

        if ($StartedMySqlProc) {
            $stoppedGracefully = $false
            if ($ResolvedXampp) {
                $mysqlAdmin = Join-Path $ResolvedXampp "mysql\bin\mysqladmin.exe"
                if (Test-Path $mysqlAdmin) {
                    try {
                        $adminArgs = @("-u", $DbUser, "--port=$DbPort")
                        if ($DbPassword -ne "") { $adminArgs += "-p$DbPassword" }
                        $adminArgs += "shutdown"
                        & $mysqlAdmin @adminArgs 2>&1 | Out-Null
                        $null = $StartedMySqlProc.WaitForExit(8000)
                        $stoppedGracefully = $StartedMySqlProc.HasExited
                    } catch {
                        $stoppedGracefully = $false
                    }
                }
            }
            if (-not $stoppedGracefully) {
                Stop-ProcessTree -ProcessId $StartedMySqlProc.Id
            }
            Write-Ok "XAMPP MySQL stopped"
        }

        Write-Host "`nAll Purity services shut down cleanly." -ForegroundColor Green
    }
}

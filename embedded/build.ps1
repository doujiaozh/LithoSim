# build.ps1 - build the LithoSim fixed-point servo firmware for the host and
# for bare-metal RISC-V, then install the assembly test case into the
# RISC-V-Emu simulator and check both execution modes.
#
#   pwsh -File build.ps1                 # full build + emulator verification
#   pwsh -File build.ps1 -SkipEmulator   # host + firmware images only
#
# Outputs
#   build/servo_host.exe        host reference binary
#   build/asm/*.s               per-module assembly from riscv-none-elf-gcc
#   build/pid_test.s            flattened single-file assembly (the test case)
#   build/pid_test.elf/.bin     linked bare-metal image
#   out/host_stdout.txt         reference stdout (byte-identical on RISC-V)
param(
    [string]$EmuPath = 'D:\Code\RISC-V-Emu',
    [string]$Toolchain = 'D:\xpack-riscv\xpack-riscv-none-elf-gcc-13.2.0-1\bin',
    [string]$HostGcc = 'D:\mingw64\bin\gcc.exe',
    [string]$Python = 'python',
    [switch]$SkipEmulator
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$Modules = @('fxmath', 'pid_control', 'servo_sim', 'console', 'main')
$RiscvFlags = @(
    '-std=c99', '-O2', '-Wall', '-Wextra',
    '-march=rv32ima_zicsr', '-mabi=ilp32', '-mcmodel=medany',
    '-mno-relax', '-msmall-data-limit=0',
    '-ffreestanding', '-fno-builtin', '-fno-stack-protector',
    '-DSERVO_BARE_METAL',
    '-I', 'include'
)

foreach ($directory in @('build', 'build/asm', 'out')) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

function Invoke-Tool {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "command failed with exit code $LASTEXITCODE`: $Exe $($Arguments -join ' ')"
    }
}

# ---------------------------------------------------------------- host build
Write-Host '== host build =='
Invoke-Tool $HostGcc @(
    '-std=c99', '-O2', '-Wall', '-Wextra', '-I', 'include',
    'src/fxmath.c', 'src/pid_control.c', 'src/servo_sim.c',
    'src/console.c', 'src/main.c', '-o', 'build/servo_host.exe'
)

& cmd /c 'build\servo_host.exe > out\host_stdout.txt'
if ($LASTEXITCODE -ne 0) { throw 'host benchmark failed' }
$hostBytes = [System.IO.File]::ReadAllBytes((Join-Path $PSScriptRoot 'out/host_stdout.txt'))
Write-Host ("host stdout: {0} bytes" -f $hostBytes.Length)
Write-Host ('  ' + (Get-Content out/host_stdout.txt | Select-Object -Last 1))

# --------------------------------------------------------------- RISC-V build
Write-Host '== riscv-none-elf build =='
foreach ($module in $Modules) {
    Invoke-Tool "$Toolchain\riscv-none-elf-gcc.exe" ($RiscvFlags + @(
        '-S', "src/$module.c", '-o', "build/asm/$module.s"))
    Write-Host "  compiled src/$module.c"
}

$mergeArguments = @('tools/merge_asm.py', '--out', 'build/pid_test.s',
                    'start=src/start_rv32.s')
foreach ($module in $Modules) {
    $mergeArguments += "$module=build/asm/$module.s"
}
Invoke-Tool $Python $mergeArguments

Invoke-Tool "$Toolchain\riscv-none-elf-as.exe" @(
    '-march=rv32ima_zicsr', '-mabi=ilp32',
    '-o', 'build/pid_test.o', 'build/pid_test.s')
Invoke-Tool "$Toolchain\riscv-none-elf-ld.exe" @(
    '-m', 'elf32lriscv', '--no-relax', '-T', 'link.ld',
    '-o', 'build/pid_test.elf', 'build/pid_test.o')
Invoke-Tool "$Toolchain\riscv-none-elf-objcopy.exe" @(
    '-O', 'binary', 'build/pid_test.elf', 'build/pid_test.bin')
$image = Get-Item build/pid_test.bin
Write-Host ("  image: {0} bytes" -f $image.Length)

Copy-Item build/pid_test.s out/pid_test.s -Force
Copy-Item build/pid_test.bin out/pid_test.bin -Force

if ($SkipEmulator) {
    Write-Host '== emulator step skipped =='
    exit 0
}

# --------------------------------------------------------- install into emu
Write-Host '== installing test case into RISC-V-Emu =='
$emuTests = Join-Path $EmuPath 'tests'
foreach ($directory in @('src', 'bin', 'expected')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $emuTests $directory) | Out-Null
}
Copy-Item build/pid_test.s (Join-Path $emuTests 'src/pid_control.s') -Force
Copy-Item build/pid_test.bin (Join-Path $emuTests 'bin/pid_control.bin') -Force
Copy-Item out/host_stdout.txt (Join-Path $emuTests 'expected/pid_control_stdout.txt') -Force

# ------------------------------------------------------------ emulator check
$emuExe = Join-Path $EmuPath 'build/rv32emu.exe'
if (-not (Test-Path $emuExe)) { throw "missing emulator: $emuExe" }

function Invoke-Emulator {
    param([string]$Mode, [string]$Binary, [string]$Tag)
    $arguments = @()
    if ($Mode -eq 'jit') { $arguments += '--jit' }
    $arguments += $Binary
    $stdout = Join-Path $PSScriptRoot "out/emu_$Tag.txt"
    $stderr = Join-Path $PSScriptRoot "out/emu_$Tag.err"
    $start = Get-Date
    $process = Start-Process -FilePath $emuExe -ArgumentList $arguments `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
        -NoNewWindow -Wait -PassThru
    $elapsed = (Get-Date) - $start
    return [pscustomobject]@{
        Code = $process.ExitCode
        Stdout = $stdout
        Stderr = $stderr
        Seconds = $elapsed.TotalSeconds
    }
}

$binary = Join-Path $emuTests 'bin/pid_control.bin'
$failures = 0
foreach ($mode in @('interp', 'jit')) {
    $result = Invoke-Emulator -Mode $mode -Binary $binary -Tag $mode
    $bytes = [System.IO.File]::ReadAllBytes($result.Stdout)
    $match = ($result.Code -eq 0) -and ($bytes.Length -eq $hostBytes.Length)
    if ($match) {
        for ($i = 0; $i -lt $bytes.Length; $i++) {
            if ($bytes[$i] -ne $hostBytes[$i]) { $match = $false; break }
        }
    }
    $summary = (Get-Content $result.Stdout | Select-Object -Last 1)
    if ($match) {
        Write-Host ("PASS {0}/pid_control in {1:N2}s ({2} bytes identical)" -f
            $mode, $result.Seconds, $bytes.Length)
        Write-Host ("  " + $summary)
    } else {
        $failures += 1
        Write-Host ("FAIL {0}/pid_control exit={1} bytes={2} expected={3}" -f
            $mode, $result.Code, $bytes.Length, $hostBytes.Length)
        Get-Content $result.Stderr | Select-Object -First 5 | ForEach-Object { Write-Host "  $_" }
    }
}

if ($failures -ne 0) { exit 1 }
Write-Host '== firmware verified on the RISC-V emulator =='

$emu = "$env:LOCALAPPDATA\Android\Sdk\emulator\emulator.exe"
$avd = "$env:USERPROFILE\.android\avd\medium_phone.avd"
if (-not (Get-Process *qemu* -ErrorAction SilentlyContinue)) {
    Get-ChildItem "$avd\*.lock" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}
& $emu -avd medium_phone -no-audio -no-snapshot -memory 3584

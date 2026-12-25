<#
.SYNOPSIS
  Create / start / stop / delete the lab GPU VMs on Azure and sync this repo to them.

.EXAMPLE
  ./scripts/azure/gpu-vm.ps1 create t4        # NVIDIA T4  (Standard_NC4as_T4_v3,   ~$0.53/h in East US)
  ./scripts/azure/gpu-vm.ps1 create v710      # AMD V710   (Standard_NV24ads_V710_v5, ~$2.00/h, ROCm)
  ./scripts/azure/gpu-vm.ps1 sync t4          # copy the repo to ~/gpu on the VM
  ./scripts/azure/gpu-vm.ps1 ssh t4           # interactive shell
  ./scripts/azure/gpu-vm.ps1 stop t4          # deallocate: compute billing stops, disk (~$0.03/h) remains
  ./scripts/azure/gpu-vm.ps1 delete all       # delete the whole resource group: billing stops completely

.NOTES
  Costs: you pay per minute while the VM is running (allocated). "stop" deallocates. Every VM gets an
  auto-shutdown at 22:00 UTC as a safety net. SSH is opened to your current public IP only.
  GPU quota is per VM family and region and starts at 0 on new subscriptions; request it first
  (az quota update ... or Portal > Quotas > Compute).
#>
param(
  [Parameter(Mandatory)][ValidateSet('create', 'start', 'stop', 'delete', 'ssh', 'ip', 'sync', 'status')][string]$Action,
  [Parameter(Mandatory)][ValidateSet('t4', 'v710', 'all')][string]$Gpu,
  [switch]$Spot
)
$ErrorActionPreference = 'Stop'

$ResourceGroup = 'rg-gpu-lab'
$Location = 'eastus'
$User = 'azureuser'
$Key = Join-Path $env:USERPROFILE '.ssh/gpu_lab_ed25519'
$Image = 'Canonical:ubuntu-24_04-lts:server:latest'   # Ubuntu 24.04 LTS, Gen2
$Vms = @{
  t4   = @{ Name = 'gpu-t4';   Size = 'Standard_NC4as_T4_v3' }
  v710 = @{ Name = 'gpu-v710'; Size = 'Standard_NV24ads_V710_v5' }
}
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot '../..')

function Get-Targets { if ($Gpu -eq 'all') { return $Vms.Keys } else { return @($Gpu) } }

function Get-VmIp([string]$name) {
  az vm show -d -g $ResourceGroup -n $name --query publicIps -o tsv
}

function New-LabVm([string]$gpuKey) {
  $vm = $Vms[$gpuKey]
  if (-not (Test-Path "$Key.pub")) { throw "SSH key $Key.pub not found (ssh-keygen -t ed25519 -f $Key)" }
  az group create -n $ResourceGroup -l $Location -o none
  $myIp = (Invoke-RestMethod -Uri 'https://api.ipify.org').Trim()
  $cmd = @(
    'vm', 'create', '-g', $ResourceGroup, '-n', $vm.Name, '--size', $vm.Size, '--image', $Image,
    '--admin-username', $User, '--ssh-key-values', "$Key.pub",
    # Trusted Launch (Secure Boot) refuses unsigned DKMS kernel modules such as GPU drivers built on
    # the VM, so this lab uses the Standard security type.
    '--security-type', 'Standard',
    '--os-disk-size-gb', '128', '--storage-sku', 'Premium_LRS',
    '--public-ip-sku', 'Standard', '--nsg-rule', 'NONE', '-o', 'table'
  )
  if ($Spot) { $cmd += @('--priority', 'Spot', '--eviction-policy', 'Deallocate', '--max-price', '-1') }
  az @cmd
  # Open SSH to this machine's public IP only (not the whole internet).
  $nsg = az network nsg list -g $ResourceGroup --query "[?contains(name,'$($vm.Name)')].name | [0]" -o tsv
  az network nsg rule create -g $ResourceGroup --nsg-name $nsg -n ssh-from-me --priority 1000 `
    --source-address-prefixes "$myIp/32" --destination-port-ranges 22 --protocol Tcp --access Allow -o none
  az vm auto-shutdown -g $ResourceGroup -n $vm.Name --time 2200 -o none
  Write-Host "Created $($vm.Name) at $(Get-VmIp $vm.Name); SSH allowed from $myIp; auto-shutdown 22:00 UTC"
}

function Sync-Repo([string]$gpuKey) {
  $ip = Get-VmIp $Vms[$gpuKey].Name
  # tar over ssh, no rsync needed. Git for Windows' GNU tar is preferred: the built-in Windows
  # tar.exe crashes on non-ASCII file names.
  $gitTar = Join-Path (Split-Path (Split-Path (Get-Command git).Source)) 'usr\bin\tar.exe'
  $tarExe = if (Test-Path $gitTar) { $gitTar } else { 'tar' }
  Push-Location $RepoRoot
  try {
    & $tarExe --force-local --exclude=.git --exclude=results --exclude='labs/bin' --exclude='*.ipynb_checkpoints' `
      --exclude='__pycache__' -cf "$env:TEMP/gpu-lab.tar" .
    if ($LASTEXITCODE -ne 0) { throw "tar failed ($LASTEXITCODE)" }
    scp -i $Key -o StrictHostKeyChecking=accept-new "$env:TEMP/gpu-lab.tar" "${User}@${ip}:/tmp/gpu-lab.tar"
    ssh -i $Key "${User}@${ip}" 'mkdir -p ~/gpu && tar -xf /tmp/gpu-lab.tar -C ~/gpu && echo synced'
  } finally { Pop-Location }
}

switch ($Action) {
  'create' { foreach ($g in Get-Targets) { New-LabVm $g } }
  'start'  { foreach ($g in Get-Targets) { az vm start -g $ResourceGroup -n $Vms[$g].Name -o none; Write-Host "$g started at $(Get-VmIp $Vms[$g].Name)" } }
  'stop'   { foreach ($g in Get-Targets) { az vm deallocate -g $ResourceGroup -n $Vms[$g].Name -o none; Write-Host "$g deallocated" } }
  'status' { az vm list -d -g $ResourceGroup --query "[].{name:name, size:hardwareProfile.vmSize, state:powerState, ip:publicIps}" -o table }
  'ip'     { foreach ($g in Get-Targets) { Get-VmIp $Vms[$g].Name } }
  'ssh'    { ssh -i $Key -o StrictHostKeyChecking=accept-new "${User}@$(Get-VmIp $Vms[$Gpu].Name)" }
  'sync'   { foreach ($g in Get-Targets) { Sync-Repo $g } }
  'delete' {
    if ($Gpu -eq 'all') { az group delete -n $ResourceGroup --yes --no-wait; Write-Host "Deleting resource group $ResourceGroup" }
    else { az vm delete -g $ResourceGroup -n $Vms[$Gpu].Name --yes -o none; Write-Host "Deleted VM $($Vms[$Gpu].Name) (its disk/IP/NIC remain until 'delete all')" }
  }
}

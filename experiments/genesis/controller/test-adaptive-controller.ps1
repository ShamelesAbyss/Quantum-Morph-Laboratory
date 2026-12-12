[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$stage=Join-Path $PSScriptRoot 'record-specialization-stage.ps1'
& $stage -SelfTest
$tempBase=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd([IO.Path]::DirectorySeparatorChar)+[IO.Path]::DirectorySeparatorChar
$root=Join-Path $tempBase ('qml-genesis-policy-test-'+[Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory $root -ErrorAction Stop|Out-Null
function Write-Fixture([string]$Path,$Value){[IO.File]::WriteAllText($Path,($Value|ConvertTo-Json -Depth 20)+"`n",[Text.UTF8Encoding]::new($false))}
try{
 $reps=@()
 foreach($id in @('original-bf16','int3-general','qmr-300-general')){
  $file="$id.qmf";[IO.File]::WriteAllBytes((Join-Path $root $file),[byte[]]@(1,2,3,4))
  $rep=@{id=$id;artifact=$file;artifact_sha256=(Get-FileHash (Join-Path $root $file)).Hash.ToLowerInvariant();reports=@{}}
  foreach($suite in @('titan-suite-v1','chimera-suite-v1','scribe-suite-v1')){
   $n=if($suite -ceq 'scribe-suite-v1'){16}else{12};$name="$id-$suite.json"
   $rep.reports[$suite]=$name
   $cases=@(1..$n|ForEach-Object {@{id="case$_";passed=$false;finish_reason='eos_token'}})
   $report=@{suite=$suite;cases=$cases;summary=@{total_cases=$n;passed_cases=0};temperature=0;max_tokens=1024;runtime=@{context_limit=2048;requested_backend='gpu-hybrid';kv_cache_mode='int8'};artifact=@{qmf_path=(Join-Path $root $file)};scribe_protocol=@{input_sha256=@{qmf=$rep.artifact_sha256}}}
   Write-Fixture (Join-Path $root $name) $report
  }
  $reps+=,$rep
 }
 $index=@{model_id='fixture/authorized';source_revision=('a'*40);initial_representations=$reps};$indexPath=Join-Path $root 'index.json';Write-Fixture $indexPath $index
 & $stage -CampaignIndex $indexPath -EvidenceRoot $root -OutputDirectory (Join-Path $root 'all-below')
 $plan=Get-Content (Join-Path $root 'all-below/next-stage-plan.json') -Raw|ConvertFrom-Json
 if($plan.action -cne 'skip-specialization' -or $plan.maximum_identical_artifact_compressions -ne 0){throw 'End-to-end unqualified run queued compression'}
 $reportPath=Join-Path $root 'int3-general-titan-suite-v1.json';$report=Get-Content $reportPath -Raw|ConvertFrom-Json -AsHashtable
 foreach($i in 0..8){$report.cases[$i].passed=$true};$report.summary.passed_cases=9;Write-Fixture $reportPath $report
 & $stage -CampaignIndex $indexPath -EvidenceRoot $root -OutputDirectory (Join-Path $root 'one-qualifier')
 $plan=Get-Content (Join-Path $root 'one-qualifier/next-stage-plan.json') -Raw|ConvertFrom-Json
 if($plan.action -cne 'run-conditional-specialization' -or $plan.maximum_identical_artifact_compressions -ne 1 -or $plan.analyses_for_each_qualifier.Count -ne 1 -or $plan.analyses_for_each_qualifier[0].representation -cne 'int3-general'){throw 'End-to-end independent qualifier not enforced'}
 $failed=$false;try{& $stage -CampaignIndex $indexPath -EvidenceRoot $root -OutputDirectory (Join-Path $root 'one-qualifier')}catch{$failed=$true};if(!$failed){throw 'Existing checkpoint overwritten'}
 [IO.File]::WriteAllBytes((Join-Path $root 'int3-general.qmf'),[byte[]]@(9,9,9,9))
 $failed=$false;try{& $stage -CampaignIndex $indexPath -EvidenceRoot $root -OutputDirectory (Join-Path $root 'mutated')}catch{$failed=$true};if(!$failed){throw 'Changed artifact accepted'}
 Write-Output 'End-to-end controller regressions passed: no qualification, one independent qualifier, exclusive checkpoint preservation and changed-artifact rejection. Synthetic bytes only, no QMF inference/compression.'
}finally{
 $resolved=[IO.Path]::GetFullPath($root)
 if(!$resolved.StartsWith($tempBase,[StringComparison]::OrdinalIgnoreCase) -or [IO.Path]::GetFileName($resolved) -cnotmatch '\Aqml-genesis-policy-test-[0-9a-f]{32}\z'){throw 'Refusing test cleanup outside its verified temporary namespace'}
 Remove-Item -LiteralPath $resolved -Recurse -Force
}
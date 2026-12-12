[CmdletBinding()]
param([switch]$SelfTest,[string]$CampaignIndex,[string]$EvidenceRoot,[string]$OutputDirectory)
$ErrorActionPreference='Stop'
$script:GenesisAdaptiveCanonicalPolicyPath=Join-Path $PSScriptRoot '../policies/adaptive-specialization-v1.json'
$policyEvaluator=Join-Path $PSScriptRoot 'evaluate-specialization.ps1'
function Resolve-EvidencePath([string]$Root,[string]$Relative){
    if(!$Relative -or $Relative.Contains(':') -or $Relative.Contains('\') -or $Relative.StartsWith('/') -or @($Relative.Split('/')|Where-Object {$_ -in @('','..','.')} ).Count){throw 'Unsafe/nonportable evidence reference'}
    $base=[IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar)+[IO.Path]::DirectorySeparatorChar
    $path=[IO.Path]::GetFullPath((Join-Path $base $Relative))
    if(!$path.StartsWith($base,[StringComparison]::OrdinalIgnoreCase)){throw 'Evidence escaped root'}
    $cursor=$path
    while($cursor -and $cursor.Length -ge $base.TrimEnd([IO.Path]::DirectorySeparatorChar).Length){if(Test-Path -LiteralPath $cursor){$f=Get-Item -LiteralPath $cursor -Force;if($f.LinkType -or ($f.Attributes -band [IO.FileAttributes]::ReparsePoint)){throw 'Linked evidence rejected'}};$cursor=Split-Path $cursor}
    return $path
}
function Score-NativeReport($Report,[string]$Suite){
        $policy=[IO.File]::ReadAllText(($script:GenesisAdaptiveCanonicalPolicyPath))|ConvertFrom-Json -AsHashtable
    if($Suite -cnotin @($policy.qualification.thresholds.Keys)){throw 'Unknown frozen suite'}
    $total=$policy.qualification.thresholds[$Suite].total
    if($Report.suite -cne $Suite -or $Report.cases -isnot [array] -or $Report.cases.Count -ne $total -or $Report.summary.total_cases -ne $total -or @($Report.cases.id|Select-Object -Unique).Count -ne $total -or @($Report.cases|Where-Object {$_.passed -isnot [bool] -or $_.finish_reason -ceq 'callback_cancelled'}).Count){throw 'Incomplete/malformed native report'}
    [long]$passed=@($Report.cases|Where-Object {$_.passed}).Count
    if($Report.summary.passed_cases -ne $passed){throw 'Native summary disagrees with individual outcomes'}
    if($Report.temperature -ne 0 -or $Report.max_tokens -ne 1024 -or $Report.runtime.context_limit -ne 2048 -or $Report.runtime.requested_backend -cne 'gpu-hybrid' -or $Report.runtime.kv_cache_mode -cne 'int8'){throw 'Frozen initial benchmark settings differ'}
    return @{passed=$passed;total=$total}
}
function Get-AdaptiveNextStage($Qualification){
    $policyPath=$script:GenesisAdaptiveCanonicalPolicyPath
    $policy=[IO.File]::ReadAllText($policyPath)|ConvertFrom-Json -AsHashtable -Depth 20
    if($Qualification.policy_sha256 -cne (Get-FileHash $policyPath).Hash.ToLowerInvariant() -or $Qualification.policy_version -ne $policy.version -or $Qualification.initial_evaluation_complete -ne $true -or $Qualification.qualifies -isnot [bool]){throw 'Qualification checkpoint is unverified or uses another policy'}
    if($Qualification.qualifies -and !$Qualification.qualifiers.Count){throw 'Qualified checkpoint lacks reasons'}
    [ordered]@{format='genesis-adaptive-next-stage-v1';model_id=$Qualification.model_id;source_revision=$Qualification.source_revision;policy_sha256=$Qualification.policy_sha256;action=$(if($Qualification.qualifies){'run-conditional-specialization'}else{'skip-specialization'});profile=$(if($Qualification.qualifies){$policy.specialization.on_qualified}else{$null});calibration_corpus=$(if($Qualification.qualifies){$policy.specialization.calibration_corpus}else{$null});maximum_identical_artifact_compressions=$(if($Qualification.qualifies){1}else{0});analyses_for_each_qualifier=$Qualification.qualifiers;required_post_specialization_suites=$policy.specialization.evaluate_all_established_suites;requires_separately_authorized_model_scope=$true;authorizes_additional_models=$false;authorizes_additional_general_profiles=$false;next_after_research='Publish and verify HF/GitHub, audited cleanup, final report, pause'}
}
if($SelfTest){
    & $policyEvaluator -SelfTest
    foreach($path in @('../x','x/../y','/x','C:/x','x\y','x//y')){$bad=$false;try{$null=Resolve-EvidencePath $PSScriptRoot $path}catch{$bad=$true};if(!$bad){throw 'Unsafe evidence path accepted'}}
    $cases=@(1..12|ForEach-Object {@{id="case$_";passed=($_ -le 9);finish_reason='eos_token'}})
    $report=@{suite='titan-suite-v1';cases=$cases;summary=@{total_cases=12;passed_cases=9};temperature=0;max_tokens=1024;runtime=@{context_limit=2048;requested_backend='gpu-hybrid';kv_cache_mode='int8'}}
    if((Score-NativeReport $report 'titan-suite-v1').passed -ne 9){throw 'Native case score extraction failed'}
    $report.summary.passed_cases=10;$bad=$false;try{$null=Score-NativeReport $report 'titan-suite-v1'}catch{$bad=$true};if(!$bad){throw 'Fabricated summary score accepted'}
    $report.summary.passed_cases=9;$report.cases[0].finish_reason='callback_cancelled';$bad=$false;try{$null=Score-NativeReport $report 'titan-suite-v1'}catch{$bad=$true};if(!$bad){throw 'Interrupted report accepted'}
        $tokens=$null;$errors=$null;$ast=[Management.Automation.Language.Parser]::ParseFile($policyEvaluator,[ref]$tokens,[ref]$errors)
    foreach($f in $ast.FindAll({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -in @('Get-AdaptiveQualification','New-QualificationFixture')},$false)){Invoke-Expression $f.Extent.Text}
    $fixture=New-QualificationFixture;$q=Get-AdaptiveQualification $fixture;$plan=Get-AdaptiveNextStage $q
    if($plan.action -cne 'skip-specialization' -or $plan.maximum_identical_artifact_compressions -ne 0){throw 'Unqualified model would compress'}
    $fixture.results[0].passed=9;$fixture.results[4].passed=9;$q=Get-AdaptiveQualification $fixture;$plan=Get-AdaptiveNextStage $q
    if($plan.action -cne 'run-conditional-specialization' -or $plan.profile -cne 'qmr-275' -or $plan.maximum_identical_artifact_compressions -ne 1 -or $plan.analyses_for_each_qualifier.Count -ne 2 -or $plan.required_post_specialization_suites.Count -ne 4){throw 'Independent qualifiers failed to queue one shared artifact/all suites/distinct analyses'}
    $q.policy_sha256='0'*64;$bad=$false;try{$null=Get-AdaptiveNextStage $q}catch{$bad=$true};if(!$bad){throw 'Wrong-policy checkpoint accepted'}
    Write-Output 'Controller checkpoint self-tests passed: canonical evaluator, six path failures, native case extraction, altered summary and interrupted report rejection. No model/source/GPU/network operations.';return
}
if(!$CampaignIndex -or !$EvidenceRoot -or !$OutputDirectory){throw 'Explicit index, evidence root and fresh checkpoint output required'}
if((Get-Item -LiteralPath $CampaignIndex).Length -gt 2MB){throw 'Campaign index exceeds size bound'}
if(Test-Path -LiteralPath $OutputDirectory){throw 'Preserve existing qualification checkpoint; verify it instead of overwriting'}
$index=[IO.File]::ReadAllText($CampaignIndex)|ConvertFrom-Json -AsHashtable -Depth 20
$records=@();$representations=@()
foreach($rep in @($index.initial_representations)){
    $artifact=Resolve-EvidencePath $EvidenceRoot $rep.artifact
    if($rep.artifact_sha256 -cnotmatch '\A[0-9a-f]{64}\z' -or (Get-FileHash -LiteralPath $artifact).Hash.ToLowerInvariant() -cne $rep.artifact_sha256){throw 'Artifact full-file digest differs from controller claim'}
    $representations+=@{id=$rep.id;artifact_sha256=$rep.artifact_sha256}
    foreach($suite in @('titan-suite-v1','chimera-suite-v1','scribe-suite-v1')){
        $path=Resolve-EvidencePath $EvidenceRoot $rep.reports[$suite]
        if((Get-Item -LiteralPath $path).Length -gt 16MB){throw 'Native report exceeds bounded input size'}
        $report=[IO.File]::ReadAllText($path)|ConvertFrom-Json -AsHashtable -Depth 50
        $score=Score-NativeReport $report $suite
        $declared=$report.artifact.qmf_path
        if(![IO.Path]::IsPathRooted($declared)){$declared=Join-Path (Split-Path $path) $declared}
        if(![IO.Path]::GetFullPath($declared).Equals($artifact,[StringComparison]::OrdinalIgnoreCase)){throw 'Report is bound to a different artifact'}
        if($suite -ceq 'scribe-suite-v1' -and $report.scribe_protocol.input_sha256.qmf -cne $rep.artifact_sha256){throw 'SCRIBE artifact digest mismatch'}
        $records+=@{representation=$rep.id;artifact_sha256=$rep.artifact_sha256;suite=$suite;passed=$score.passed;total=$score.total;completed=$true;report_sha256=(Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()}
    }
}
New-Item -ItemType Directory -Path $OutputDirectory -ErrorAction Stop|Out-Null
$input=@{format='genesis-adaptive-input-v1';model_id=$index.model_id;source_revision=$index.source_revision;initial_representations=$representations;results=$records;campaign_index_sha256=(Get-FileHash -LiteralPath $CampaignIndex).Hash.ToLowerInvariant()}
$inputPath=Join-Path $OutputDirectory 'verified-score-records.json'
[IO.File]::WriteAllText($inputPath,($input|ConvertTo-Json -Depth 15)+"`n",[Text.UTF8Encoding]::new($false))
& $policyEvaluator -InputPath $inputPath -OutputPath (Join-Path $OutputDirectory 'qualification.json')
$qualification=Get-Content -LiteralPath (Join-Path $OutputDirectory 'qualification.json') -Raw|ConvertFrom-Json
$plan=Get-AdaptiveNextStage $qualification
[IO.File]::WriteAllText((Join-Path $OutputDirectory 'next-stage-plan.json'),($plan|ConvertTo-Json -Depth 20)+"`n",[Text.UTF8Encoding]::new($false))
[CmdletBinding()]
param([switch]$SelfTest,[string]$InputPath,[string]$OutputPath)
$ErrorActionPreference='Stop'
$script:GenesisAdaptiveCanonicalPolicyPath=Join-Path $PSScriptRoot '../policies/adaptive-specialization-v1.json'
# Qualification consumes controller-verified score records. It does not establish
# artifact integrity, source identity, independent replication or actual intelligence.
function Get-AdaptiveQualification($InputRecord){
    if($InputRecord.format -cne 'genesis-adaptive-input-v1' -or $InputRecord.model_id -cnotmatch '\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\z' -or $InputRecord.source_revision -cnotmatch '\A[0-9a-f]{40}\z'){throw 'Invalid campaign/source identity'}
    $policyPath=$script:GenesisAdaptiveCanonicalPolicyPath
    if((Get-Item -LiteralPath $policyPath).Length -gt 65536){throw 'Canonical policy exceeds bounded size'}
    $policy=[IO.File]::ReadAllText($policyPath)|ConvertFrom-Json -AsHashtable -Depth 20
    if($policy.schema -cne 'genesis-research-policy-v1' -or $policy.policy_id -cne 'adaptive-specialization' -or $policy.version -ne 1 -or $policy.qualification.aggregation -cne 'any_suite_in_any_initial_representation' -or $policy.qualification.require_simultaneous_thresholds -ne $false){throw 'Unsupported canonical qualification policy'}
    $specs=[ordered]@{}
    foreach($suite in @('titan-suite-v1','chimera-suite-v1','scribe-suite-v1')){
        $rule=$policy.qualification.thresholds[$suite]
        if(!$rule -or ($rule.minimum_passed -isnot [long] -and $rule.minimum_passed -isnot [int]) -or ($rule.total -isnot [long] -and $rule.total -isnot [int]) -or $rule.minimum_passed -lt 1 -or $rule.minimum_passed -gt $rule.total){throw 'Invalid canonical threshold'}
        $specs[$suite]=@([long]$rule.minimum_passed,[long]$rule.total)
    }
    if($policy.qualification.thresholds.Count -ne 3){throw 'Canonical suite inventory differs'}
    $representations=@($InputRecord.initial_representations)
    if($representations.Count -lt 1 -or $representations.Count -gt 16){throw 'Invalid authorized representation count'}
    $ids=@{}
    foreach($rep in $representations){
        if($rep.id -cnotmatch '\A[a-z0-9-]+\z' -or $rep.artifact_sha256 -cnotmatch '\A[0-9a-f]{64}\z' -or $ids.ContainsKey($rep.id)){throw 'Invalid/duplicate artifact identity'}
        $ids[$rep.id]=$rep.artifact_sha256
    }
    $records=@($InputRecord.results)
    if($records.Count -ne 3*$representations.Count){throw 'Incomplete initial evaluation; do not call it unqualified'}
    $seen=@{};$qualifiers=@();$outcomes=@()
    foreach($r in $records){
        if(!$ids.ContainsKey($r.representation) -or $r.suite -cnotin @($specs.Keys) -or $r.artifact_sha256 -cne $ids[$r.representation] -or $r.report_sha256 -cnotmatch '\A[0-9a-f]{64}\z' -or $r.completed -isnot [bool] -or !$r.completed){throw 'Unknown/incomplete/unbound score record'}
        $key=$r.representation+'|'+$r.suite
        if($seen.ContainsKey($key)){throw 'Duplicate representation/suite record'};$seen[$key]=$true
        $threshold=$specs[$r.suite][0];$total=$specs[$r.suite][1]
        if(($r.total -isnot [long] -and $r.total -isnot [int]) -or $r.total -ne $total -or $null -eq $r.passed -or $r.passed -is [bool] -or $r.passed -is [string] -or ![double]::IsFinite([double]$r.passed) -or [decimal]$r.passed -ne [long]$r.passed -or $r.passed -lt 0 -or $r.passed -gt $total){throw 'Invalid/noninteger/out-of-range score or denominator'}
        $met=[long]$r.passed -ge $threshold
        $outcome=[ordered]@{representation=$r.representation;suite=$r.suite;passed=[long]$r.passed;total=$total;threshold=$threshold;qualified=$met;artifact_sha256=$r.artifact_sha256;native_report_sha256=$r.report_sha256;reason=$(if($met){'Independently meets '+$r.suite+' threshold; other suites need not meet thresholds'}else{'Below this suite threshold; other independent qualifiers remain valid'})}
        $outcomes+=,$outcome
        if($met){$qualifiers+=,$outcome}
    }
    [ordered]@{format='genesis-adaptive-qualification-v1';policy_id=$policy.policy_id;policy_version=$policy.version;policy_path=$policy.governance.canonical_source;policy_sha256=(Get-FileHash -LiteralPath $policyPath).Hash.ToLowerInvariant();policy='independent-any-suite-any-initial-representation';model_id=$InputRecord.model_id;source_revision=$InputRecord.source_revision;initial_evaluation_complete=$true;qualifies=($qualifiers.Count -gt 0);qualifiers=$qualifiers;all_initial_outcomes=$outcomes;next_stage=$(if($qualifiers.Count){'QMR-275 LaTeX under authorized model scope; reuse one artifact for identical inputs; all established suites and distinct analysis for each qualifying benchmark'}else{'Skip specialized compression; finish normal publication, verification and cleanup'});scope='Does not authorize another model, matched-bit general profile, extra calibration strategy or application release';scientific_limit='Benchmark proxies and exploratory transfer observations do not establish increased intelligence or independently confirmed generalization'}
}
function New-QualificationFixture {
    $reps=@('original-bf16','int3-general','qmr-300-general'|ForEach-Object {[ordered]@{id=$_;artifact_sha256=('a'*64)}})
    $records=@(foreach($rep in $reps){foreach($suite in @('titan-suite-v1','chimera-suite-v1','scribe-suite-v1')){[ordered]@{representation=$rep.id;artifact_sha256=$rep.artifact_sha256;suite=$suite;passed=0;total=$(if($suite -ceq 'scribe-suite-v1'){16}else{12});completed=$true;report_sha256=('b'*64)}}})
    @{format='genesis-adaptive-input-v1';model_id='fixture/model';source_revision=('c'*40);initial_representations=$reps;results=$records}
}
if($SelfTest){
    $checks=0
    $f=New-QualificationFixture;$r=Get-AdaptiveQualification $f;if($r.qualifies -or $r.qualifiers.Count){throw 'All-below case qualified'};$checks++
    foreach($index in 0..8){$f=New-QualificationFixture;$threshold=if($f.results[$index].total -eq 16){12}else{9};$f.results[$index].passed=$threshold;$r=Get-AdaptiveQualification $f;if(!$r.qualifies -or $r.qualifiers.Count -ne 1 -or $r.qualifiers[0].representation -cne $f.results[$index].representation -or $r.qualifiers[0].suite -cne $f.results[$index].suite){throw 'Single independent suite/representation qualification failed'};$checks++;$f.results[$index].passed=$threshold-1;if((Get-AdaptiveQualification $f).qualifies){throw 'Below-boundary qualified'};$checks++}
    $f=New-QualificationFixture;$f.results[0].passed=9;$f.results[4].passed=9;$f.results[8].passed=12;$r=Get-AdaptiveQualification $f;if($r.qualifiers.Count -ne 3){throw 'Distinct multiple qualifications lost'};$checks++
    foreach($kind in @('missing','duplicate','unknown','sha','report','fraction','negative','overflow','nan','string','bool','denominator','string-total','incomplete')){
        $f=New-QualificationFixture
        switch($kind){'missing'{$f.results=$f.results[0..7]};'duplicate'{$f.results[8]=$f.results[0]};'unknown'{$f.results[0].representation='other'};'sha'{$f.results[0].artifact_sha256='d'*64};'report'{$f.results[0].report_sha256='invalid'};'fraction'{$f.results[0].passed=8.5};'negative'{$f.results[0].passed=-1};'overflow'{$f.results[0].passed=13};'nan'{$f.results[0].passed=[double]::NaN};'string'{$f.results[0].passed='9'};'bool'{$f.results[0].passed=$true};'denominator'{$f.results[0].total=16};'string-total'{$f.results[0].total='12'};'incomplete'{$f.results[0].completed=$false}}
        $rejected=$false;try{$null=Get-AdaptiveQualification $f}catch{$rejected=$true};if(!$rejected){throw "Invalid score record accepted:$kind"};$checks++
    }
    Write-Output "Adaptive specialization self-tests passed:$checks cases; independent thresholds, every representation, boundaries, multiple qualifiers and malformed/incomplete evidence. No model execution or downloads.";return
}
if(!$InputPath -or !$OutputPath){throw 'Explicit controller-verified InputPath and new OutputPath required'}
if((Get-Item -LiteralPath $InputPath).Length -gt 2MB){throw 'Qualification input exceeds bounded allocation budget'}
if(Test-Path -LiteralPath $OutputPath){throw 'Preserve existing qualification checkpoint; do not overwrite'}
$inputRecord=[IO.File]::ReadAllText($InputPath)|ConvertFrom-Json -AsHashtable -Depth 20
$result=Get-AdaptiveQualification $inputRecord
$result.input_sha256=(Get-FileHash -LiteralPath $InputPath).Hash.ToLowerInvariant();$result.evaluator_sha256=(Get-FileHash -LiteralPath $PSCommandPath).Hash.ToLowerInvariant()
$stream=[IO.File]::Open($OutputPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
try{$bytes=[Text.UTF8Encoding]::new($false).GetBytes(($result|ConvertTo-Json -Depth 20)+"`n");$stream.Write($bytes);$stream.Flush($true)}finally{$stream.Dispose()}
Write-Output "Adaptive qualification recorded:$OutputPath; qualifies=$($result.qualifies); independent qualifiers=$($result.qualifiers.Count)"
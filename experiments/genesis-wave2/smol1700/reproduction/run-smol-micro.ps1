# Requires PowerShell 7. Sequential native inference only; generated text is never executed.
[CmdletBinding()]
param(
    [switch]$SelfTest,
    [string]$Executable,
    [string]$Model,
    [string]$Config,
    [string]$Tokenizer,
    [string]$SourceCheckpoint,
    [string]$SourceProvenance,
    [string]$OutputDirectory,
    [ValidateSet('original-bf16','int3-general','qmr-300-general','qmr-275-general','qmr-275-latex')][string]$Representation,
    [string]$Suite = "$PSScriptRoot/micro-suite-v1.json",
    [ValidateRange(60,3600)][int]$TimeoutSeconds = 600
)
$ErrorActionPreference='Stop'
$FrozenSuiteSha='e714dd1b6c1e5157e6d69b2a9638bda90d0a74f2d6baa923a5926e263f2b6089'
$LegacyExecutableSha='ab0af5f5491a5de302b9b4eb46c7b8304f73569ea8c55e49bf728ce7da966344'

function Get-Sha([string]$Path) {(Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()}
function Read-Json([string]$Path,[long]$Limit=4MB) {
    if((Get-Item -LiteralPath $Path).Length -gt $Limit){throw "JSON evidence exceeds bound: $Path"}
    Get-Content -LiteralPath $Path -Raw|ConvertFrom-Json -AsHashtable
}
function Write-NewText([string]$Path,[string]$Text) {
    $stream=[IO.File]::Open($Path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
    try {$stream.Write([Text.UTF8Encoding]::new($false).GetBytes($Text));$stream.Flush($true)}finally{$stream.Dispose()}
}
function New-JsonText($Value) {($Value|ConvertTo-Json -Depth 30)+"`n"}
function Assert-SameJson($Left,$Right,[string]$Message) {
    if(($Left|ConvertTo-Json -Depth 30 -Compress) -cne ($Right|ConvertTo-Json -Depth 30 -Compress)){throw $Message}
}
function Strict-JsonObject([string]$Text,$Expected) {
    $actual=$null;$wanted=$null
    try {
        $actual=[Text.Json.JsonDocument]::Parse($Text)
        $wanted=[Text.Json.JsonDocument]::Parse(($Expected|ConvertTo-Json -Depth 5 -Compress))
        if($actual.RootElement.ValueKind -ne [Text.Json.JsonValueKind]::Object){return $false}
        $seen=[Collections.Generic.Dictionary[string,Text.Json.JsonElement]]::new([StringComparer]::Ordinal)
        foreach($p in $actual.RootElement.EnumerateObject()){if(!$seen.TryAdd($p.Name,$p.Value)){return $false}}
        $properties=@($wanted.RootElement.EnumerateObject())
        if($seen.Count -ne $properties.Count){return $false}
        foreach($p in $properties){
            if(!$seen.ContainsKey($p.Name)){return $false}
            $value=$seen[$p.Name];$expectedValue=$p.Value
            if($value.ValueKind -ne $expectedValue.ValueKind){return $false}
            switch($expectedValue.ValueKind){
                'String' {if($value.GetString() -cne $expectedValue.GetString()){return $false}}
                'Number' {[long]$a=0;[long]$b=0;if(!$value.TryGetInt64([ref]$a) -or !$expectedValue.TryGetInt64([ref]$b) -or $a -ne $b){return $false}}
                'True' {}
                'False' {}
                default {return $false}
            }
        }
        return $true
    }catch{return $false}finally{if($actual){$actual.Dispose()};if($wanted){$wanted.Dispose()}}
}
function Test-Answer([string]$Text,$Task) {
    switch($Task.checker){
        'exact' {return $Text.Trim() -ceq $Task.expected}
        'json_object' {return Strict-JsonObject $Text.Trim() $Task.expected}
        'unscored' {return $null}
        default {throw 'Unknown MICRO checker'}
    }
}
function Get-Score($Native,$Task,[long[]]$EosIds,[bool]$AllowLegacy=$false) {
    $modern=$Native.Contains('finish_reason')
    if($modern){
        $complete=$Native.finish_reason -ceq 'eos_token';$guard=$complete;$finish=$Native.finish_reason;$status='observed_native_finish_reason'
        if($complete -and ($null -eq $Native.generated_token_ids -or @($Native.generated_token_ids).Count -eq 0 -or $Native.generated_token_ids[-1] -notin $EosIds)){throw 'Native EOS finish disagrees with pinned EOS identity'}
    }else{
        if(!$AllowLegacy -or $Native.Contains('generated_token_ids') -or $Native.Contains('prompt_token_ids')){throw 'Unrecognized/partial legacy generation schema'}
        $complete=$null;$finish='unavailable';$status='legacy_inferred_not_capped'
        $guard=$null -ne $Native.generated_tokens -and $null -ne $Native.prompt_tokens -and $Native.generated_tokens -ge 0 -and $Native.generated_tokens -lt 128 -and $Native.prompt_tokens -gt 0 -and $Native.prompt_tokens+128 -le 2048
        if(!$guard){$status='legacy_cap_or_context_guard_failed'}
    }
    [ordered]@{scored=($Task.checker -cne 'unscored');passed=$(if($Task.checker -ceq 'unscored'){$null}else{[bool](Test-Answer $Native.generated_text $Task) -and $guard});text_contract_match=(Test-Answer $Native.generated_text $Task);completion_guard_passed=$guard;generation_complete=$complete;finish_reason=$finish;completion_evidence=$status;native_token_schema=$(if($modern){'actual_ids_and_finish_reason'}else{'legacy_no_ids_or_finish_reason'})}
}
function Assert-Native($Native,$Task,[string]$ModelPath,[long[]]$EosIds,[long]$VocabSize,[bool]$AllowLegacy=$false) {
    if($Native.generated_text -isnot [string] -or $Native.formatted_prompt -isnot [string] -or $Native.prompt -cne $Task.prompt -or [IO.Path]::GetFullPath($Native.qmf_path) -cne [IO.Path]::GetFullPath($ModelPath)){throw 'Native prompt/model identity mismatch'}
    if($null -eq $Native.generated_tokens -or $null -eq $Native.prompt_tokens -or $Native.generated_tokens -lt 0 -or $Native.generated_tokens -gt 128 -or $Native.prompt_tokens -lt 1 -or $Native.prompt_tokens+$Native.generated_tokens -gt 2048){throw 'Native token counts exceed the fixed MICRO budget'}
    $modern=$Native.Contains('finish_reason')
    if($modern){
        if($null -eq $Native.generated_token_ids -or $null -eq $Native.prompt_token_ids -or @($Native.generated_token_ids).Count -ne $Native.generated_tokens -or @($Native.prompt_token_ids).Count -ne $Native.prompt_tokens){throw 'Native actual token ID/count mismatch'}
        foreach($id in @($Native.prompt_token_ids)+@($Native.generated_token_ids)){if($id -isnot [long] -and $id -isnot [int]){throw 'Noninteger token ID'};if($id -lt 0 -or $id -ge $VocabSize){throw 'Token ID outside pinned vocabulary'}}
        if($Native.finish_reason -cnotin @('eos_token','max_tokens','context_limit')){throw 'Unexpected native finish reason'}
        for($i=0;$i -lt $Native.generated_token_ids.Count;$i++){if($Native.generated_token_ids[$i] -in $EosIds -and $i -ne $Native.generated_token_ids.Count-1){throw 'Nonterminal EOS token in native response'}}
    }
    foreach($name in @('elapsed_ms','tokens_per_second')){if($null -eq $Native[$name] -or ![double]::IsFinite([double]$Native[$name]) -or [double]$Native[$name] -lt 0){throw "Invalid native measurement $name"}}
    foreach($name in @('prefill_ms','decode_ms','decode_tokens_per_second')){if(($modern -and $null -eq $Native[$name]) -or ($null -ne $Native[$name] -and (![double]::IsFinite([double]$Native[$name]) -or [double]$Native[$name] -lt 0))){throw "Invalid native measurement $name"}}
    if($null -ne $Native.time_to_first_token_ms -and (![double]::IsFinite([double]$Native.time_to_first_token_ms) -or $Native.time_to_first_token_ms -lt 0)){throw 'Invalid native TTFT'}
    $null=Get-Score $Native $Task $EosIds $AllowLegacy
}
function Evidence-File([string]$Root,[string]$Relative) {
    if($Relative -cnotmatch '\Aattempt-\d{4}/(?:native\.json|native-stderr\.txt|response\.txt|prompt\.txt)\z'){throw 'Unsafe completed evidence path'}
    $path=Join-Path $Root $Relative
    $meta=Get-Item -LiteralPath $path
    if($meta.Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Evidence may not be a link'}
    $canonical=[IO.Path]::GetFullPath($path);$prefix=[IO.Path]::GetFullPath($Root).TrimEnd('\','/')+[IO.Path]::DirectorySeparatorChar
    if(!$canonical.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase)){throw 'Evidence path escaped case directory'}
    return $canonical
}
function Assert-PlainDirectory([string]$Path) {
    $item=Get-Item -LiteralPath $Path
    if(!$item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)){throw 'Output evidence directory may not be a link'}
}
function Replay-Completed([string]$CaseDirectory,$Record,$Task,$RunIdentity,[string]$ModelPath,[long[]]$EosIds,[long]$VocabSize,[bool]$AllowLegacy=$false) {
    Assert-PlainDirectory $CaseDirectory
    if($Record.id -cne $Task.id -or $Record.run_identity_sha256 -cne $RunIdentity -or $Record.native_exit_code -ne 0){throw 'Completed case identity/native exit mismatch'}
    if($Record.native_json_file -cnotmatch '\A(attempt-\d{4})/native\.json\z'){throw 'Invalid native evidence reference'}
    $attempt=$Matches[1];Assert-PlainDirectory (Join-Path $CaseDirectory $attempt)
    $actualPaths=@($Record.files.path|Sort-Object) -join '|'
    $expectedPaths=@("$attempt/native.json","$attempt/native-stderr.txt","$attempt/prompt.txt","$attempt/response.txt")|Sort-Object
    $expectedPaths=$expectedPaths -join '|'
    if($Record.raw_response_file -cne "$attempt/response.txt" -or $Record.prompt_file -cne "$attempt/prompt.txt" -or $actualPaths -cne $expectedPaths){throw 'Completed evidence references differ from the hashed file set'}
    foreach($file in $Record.files){$path=Evidence-File $CaseDirectory $file.path;if((Get-Item -LiteralPath $path).Length -ne $file.bytes -or (Get-Sha $path) -cne $file.sha256){throw 'Completed evidence size/SHA-256 mismatch'}}
    if($Record.files.Count -ne 4 -or @($Record.files.path|Sort-Object -Unique).Count -ne 4){throw 'Completed evidence file set incomplete/duplicated'}
    $nativePath=Evidence-File $CaseDirectory $Record.native_json_file
    $native=Read-Json $nativePath
    Assert-Native $native $Task $ModelPath $EosIds $VocabSize $AllowLegacy
    $rawPath=Evidence-File $CaseDirectory $Record.raw_response_file
    if([IO.File]::ReadAllText($rawPath,[Text.UTF8Encoding]::new($false,$true)) -cne $native.generated_text){throw 'Raw response/native JSON differ'}
    $promptPath=Evidence-File $CaseDirectory $Record.prompt_file
    if([IO.File]::ReadAllText($promptPath,[Text.UTF8Encoding]::new($false,$true)) -cne $Task.prompt){throw 'Saved prompt differs from frozen task'}
    Assert-SameJson (Get-Score $native $Task $EosIds $AllowLegacy) $Record.score 'Completed objective decision differs from offline replay'
    if($Record.generated_tokens -ne $native.generated_tokens -or $Record.prompt_tokens -ne $native.prompt_tokens){throw 'Completed token metrics differ'}
    return $Record
}

if($PSVersionTable.PSVersion.Major -lt 7){throw 'PowerShell 7 is required'}
if((Get-Sha $Suite) -cne $FrozenSuiteSha){throw 'Frozen MICRO Suite v1 bytes changed; use a separately versioned protocol'}
$spec=Read-Json $Suite 1MB
if($spec.suite_id -cne 'divergence-micro-v1' -or $spec.tasks.Count -ne 12 -or @($spec.tasks|Where-Object checker -ne 'unscored').Count -ne 10 -or @($spec.tasks.id|Sort-Object -Unique).Count -ne 12){throw 'Invalid frozen MICRO suite'}
if($SelfTest){
    $tested=0
    foreach($task in $spec.tasks){if($task.checker -ceq 'unscored'){if($null -ne (Test-Answer 'anything' $task)){throw 'Unscored case received a score'};continue};$positive=if($task.checker -ceq 'json_object'){$task.expected|ConvertTo-Json -Compress}else{$task.expected};if(!(Test-Answer (" `n"+$positive+"`n ") $task)){throw "Positive contract failed $($task.id)"};$tested++}
    $exact=$spec.tasks[0]
    foreach($bad in @('Cat','the cat','cat.','cat cat','```cat```','<final>cat</final>','<think>cat</think>dog','dog cat')){if(Test-Answer $bad $exact){throw "Exact false positive: $bad"};$tested++}
    $json=$spec.tasks[5]
    foreach($bad in @('{"ok":"true"}','{"ok":1}','{"ok":false}','{"OK":true}','{"ok":true,"x":0}','{"ok":false,"ok":true}','{"ok":true,"ok":true}','```json {"ok":true} ```','{"ok":true} trailing','[{"ok":true}]','{"ok":true}{"ok":true}')){if(Test-Answer $bad $json){throw "JSON false positive: $bad"};$tested++}
    if(Test-Answer "red`r`nblue`r`ngreen" $spec.tasks[6]){throw 'Interior newline normalization would change the frozen contract'};$tested++
    $native=@{generated_text='cat';finish_reason='max_tokens';generated_token_ids=@([long]3)}
    if((Get-Score $native $exact @([long]2)).passed){throw 'Capped response received an objective pass'};$tested++
    $native.finish_reason='eos_token';$native.generated_token_ids=@([long]3,[long]2)
    if(!(Get-Score $native $exact @([long]2)).passed){throw 'Complete exact response did not pass'};$tested++
    $rejected=$false;try{Assert-SameJson @{sha='old'} @{sha='changed'} 'identity changed'}catch{$rejected=$true};if(!$rejected){throw 'Resume identity mismatch not rejected'};$tested++
    $temporary=Join-Path ([IO.Path]::GetTempPath()) ('qml-micro-selftest-'+[Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory $temporary|Out-Null
    try {
        $a=Join-Path $temporary 'attempt-0001';New-Item -ItemType Directory $a|Out-Null
        $p=Join-Path $a 'response.txt';Write-NewText $p 'partial preserved';$before=Get-Sha $p
        $refused=$false;try{Write-NewText $p 'replacement'}catch{$refused=$true};if(!$refused -or (Get-Sha $p) -cne $before){throw 'Exclusive evidence creation did not preserve a partial attempt'};$tested++
        foreach($bad in @('../response.txt','attempt-0001/../response.txt','C:/response.txt','attempt-0001/native.json/extra')){$refused=$false;try{$null=Evidence-File $temporary $bad}catch{$refused=$true};if(!$refused){throw 'Unsafe resume path accepted'};$tested++}
        $attempt=Join-Path $temporary 'attempt-0002';New-Item -ItemType Directory $attempt|Out-Null
        $modelPath=Join-Path $temporary 'fixture.qmf';Write-NewText $modelPath 'synthetic test only'
        $native=@{qmf_path=$modelPath;prompt=$exact.prompt;formatted_prompt='fixture prompt';prompt_tokens=1;prompt_token_ids=@([long]1);generated_tokens=2;generated_token_ids=@([long]3,[long]2);generated_text='cat';finish_reason='eos_token';elapsed_ms=1;tokens_per_second=1;prefill_ms=1;decode_ms=1;decode_tokens_per_second=1;time_to_first_token_ms=1}
        Write-NewText (Join-Path $attempt 'native.json') (New-JsonText $native)
        Write-NewText (Join-Path $attempt 'native-stderr.txt') ''
        Write-NewText (Join-Path $attempt 'response.txt') 'cat'
        Write-NewText (Join-Path $attempt 'prompt.txt') $exact.prompt
        $files=@(foreach($name in @('native.json','native-stderr.txt','response.txt','prompt.txt')){$path=Join-Path $attempt $name;[ordered]@{path="attempt-0002/$name";bytes=(Get-Item -LiteralPath $path).Length;sha256=(Get-Sha $path)}})
        $record=[ordered]@{id=$exact.id;run_identity_sha256='fixture-identity';native_exit_code=0;files=$files;native_json_file='attempt-0002/native.json';raw_response_file='attempt-0002/response.txt';prompt_file='attempt-0002/prompt.txt';score=(Get-Score $native $exact @([long]2));generated_tokens=2;prompt_tokens=1}
        $null=Replay-Completed $temporary $record $exact 'fixture-identity' $modelPath @([long]2) 1000;$tested++
        $refused=$false;try{$null=Replay-Completed $temporary $record $exact 'changed-identity' $modelPath @([long]2) 1000}catch{$refused=$true};if(!$refused){throw 'Changed run identity was reused'};$tested++
        [IO.File]::WriteAllText((Join-Path $attempt 'response.txt'),'dog')
        $refused=$false;try{$null=Replay-Completed $temporary $record $exact 'fixture-identity' $modelPath @([long]2) 1000}catch{$refused=$true};if(!$refused){throw 'Corrupt completed response was reused'};$tested++
        if((Get-Sha $p) -cne $before){throw 'Prior partial attempt changed during resume validation'};$tested++
        $legacy=@{qmf_path=$modelPath;prompt=$exact.prompt;formatted_prompt='fixture prompt';prompt_tokens=10;generated_tokens=1;generated_text='cat';elapsed_ms=1;tokens_per_second=1}
        Assert-Native $legacy $exact $modelPath @([long]2) 49152 $true
        $legacyScore=Get-Score $legacy $exact @([long]2) $true
        if(!$legacyScore.passed -or $null -ne $legacyScore.generation_complete -or $legacyScore.finish_reason -cne 'unavailable' -or $legacyScore.completion_evidence -cne 'legacy_inferred_not_capped'){throw 'Legacy below-cap policy fabricated EOS or lost its exact answer'};$tested++
        $legacy.generated_tokens=128;if((Get-Score $legacy $exact @([long]2) $true).passed){throw 'Legacy capped result passed'};$tested++
        $legacy.generated_tokens=1;$legacy.prompt_tokens=1921;if((Get-Score $legacy $exact @([long]2) $true).passed){throw 'Legacy insufficient full-budget context passed'};$tested++
        $legacy.prompt_tokens=10;$refused=$false;try{Assert-Native $legacy $exact $modelPath @([long]2) 49152 $false}catch{$refused=$true};if(!$refused){throw 'Unpinned legacy schema accepted'};$tested++
    }finally{
        $resolved=[IO.Path]::GetFullPath($temporary);$tempRoot=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\','/')+[IO.Path]::DirectorySeparatorChar
        if(!$resolved.StartsWith($tempRoot,[StringComparison]::OrdinalIgnoreCase) -or (Split-Path $resolved -Leaf) -cnotmatch '\Aqml-micro-selftest-[0-9a-f]{32}\z'){throw 'Refusing self-test cleanup outside its exact temporary namespace'}
        Assert-PlainDirectory $resolved;Remove-Item -LiteralPath $resolved -Recurse
    }
    Write-Output "MICRO self-tests passed: $tested positive/negative/identity/preservation checks; 2 unscored contracts; suiteSHA=$FrozenSuiteSha. No native execution."
    return
}

foreach($parameter in @('Executable','Model','Config','Tokenizer','SourceCheckpoint','SourceProvenance','OutputDirectory','Representation')){if([string]::IsNullOrWhiteSpace((Get-Variable $parameter -ValueOnly))){throw "Required parameter missing: $parameter"}}
$source=Read-Json $SourceProvenance 2MB
if($source.model -cnotin $spec.population -or $source.revision -cnotmatch '\A[0-9a-f]{40}\z'){throw 'Source model/revision is not an admitted MICRO foundation'}
$originalConfig=Join-Path (Split-Path ([IO.Path]::GetFullPath($SourceCheckpoint))) 'config.json'
foreach($path in @($SourceCheckpoint,$Tokenizer,$originalConfig)){
    $record=@($source.files|Where-Object filename -CEQ ([IO.Path]::GetFileName($path)))
    if($record.Count -ne 1 -or (Get-Item -LiteralPath $path).Length -ne $record[0].bytes -or (Get-Sha $path) -cne $record[0].sha256){throw 'Source checkpoint/tokenizer/config no longer matches verified upstream provenance'}
}
$original=Read-Json $originalConfig 1MB;$derived=Read-Json $Config 1MB
if($derived.max_position_embeddings -ne 2048 -or $original.Count -ne $derived.Count){throw 'Derived runtime configuration must change only context to 2048'}
foreach($key in $original.Keys){if($key -cne 'max_position_embeddings'){Assert-SameJson $original[$key] $derived[$key] "Unexpected runtime configuration change: $key"}}
[long[]]$eosIds=@($original.eos_token_id)
if($eosIds.Count -ne 1 -or $eosIds[0] -ne 2 -or $original.vocab_size -ne 49152){throw 'Unexpected SmolLM2 tokenizer/EOS contract'}
$env:RAYON_NUM_THREADS='10';if($IsWindows){(Get-Process -Id $PID).ProcessorAffinity=[IntPtr]1023}
$settings=[ordered]@{suite_sha256=$FrozenSuiteSha;runner_sha256=(Get-Sha $PSCommandPath);executable_sha256=(Get-Sha $Executable);config_sha256=(Get-Sha $Config);tokenizer_sha256=(Get-Sha $Tokenizer);backend='gpu-hybrid';kv_cache='int8';temperature=0;native_seed=42;max_generated_tokens=128;required_config_context=2048;chat=$true;rayon_threads=10;logical_cpu_affinity_mask=1023;minimum_free_ram_bytes=6442450944;powershell_version=$PSVersionTable.PSVersion.ToString()}
$allowLegacy=$settings.executable_sha256 -ceq $LegacyExecutableSha
$settings.legacy_completion_policy_enabled=$allowLegacy
$manifest=[ordered]@{suite=$spec.suite_id;study_design=$spec.study_design;source_model=$source.model;source_revision=$source.revision;source_provenance_sha256=(Get-Sha $SourceProvenance);source_checkpoint_sha256=(Get-Sha $SourceCheckpoint);source_checkpoint_bytes=(Get-Item -LiteralPath $SourceCheckpoint).Length;representation=$Representation;qmf_sha256=(Get-Sha $Model);qmf_bytes=(Get-Item -LiteralPath $Model).Length;settings=$settings}
New-Item -ItemType Directory -Path $OutputDirectory -Force|Out-Null
Assert-PlainDirectory $OutputDirectory
$manifestPath=Join-Path $OutputDirectory 'run-manifest.json'
if(!(Test-Path -LiteralPath $manifestPath) -and @(Get-ChildItem -LiteralPath $OutputDirectory -Force|Where-Object Name -ne '.runner.lock').Count){throw 'Nonempty output namespace without a verified run manifest'}
$lease=[IO.File]::Open((Join-Path $OutputDirectory '.runner.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
try {
    $manifestPath=Join-Path $OutputDirectory 'run-manifest.json'
    if(Test-Path -LiteralPath $manifestPath){Assert-SameJson (Read-Json $manifestPath) $manifest 'Resume input identities/settings differ; preserve this run and choose a new namespace'}else{if(@(Get-ChildItem -LiteralPath $OutputDirectory -Force|Where-Object Name -ne '.runner.lock').Count){throw 'Nonempty namespace without a verified run manifest'};Write-NewText $manifestPath (New-JsonText $manifest)}
    $identity=Get-Sha $manifestPath;$results=@()
    foreach($task in $spec.tasks){
        if($task.id -cnotmatch '\AM\d{2}\z'){throw 'Unsafe task ID'}
        $caseDirectory=Join-Path $OutputDirectory $task.id;New-Item -ItemType Directory $caseDirectory -Force|Out-Null
        Assert-PlainDirectory $caseDirectory
        $completed=Join-Path $caseDirectory 'completed.json'
        if(Test-Path -LiteralPath $completed){$results+=Replay-Completed $caseDirectory (Read-Json $completed) $task $identity $Model $eosIds $original.vocab_size $allowLegacy;continue}
        if(Get-Process qml -ErrorAction SilentlyContinue){throw 'Another native QML workload exists; MICRO cases must run sequentially'}
        if($IsWindows -and ([long](Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1024 -lt 6GB)){throw 'Free RAM below six GiB preflight floor'}
        $number=1;do{$attempt=Join-Path $caseDirectory ('attempt-{0:D4}' -f $number);$number++}while(Test-Path -LiteralPath $attempt)
        if($number -gt 10001){throw 'Attempt namespace exhausted; preserve evidence and review'}
        New-Item -ItemType Directory $attempt|Out-Null;Write-NewText (Join-Path $attempt 'prompt.txt') $task.prompt
        $outPath=Join-Path $attempt 'native.json';$errPath=Join-Path $attempt 'native-stderr.txt'
        $outStream=[IO.File]::Open($outPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
        $errStream=[IO.File]::Open($errPath,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::Read)
        $process=$null;$failure=$null;[long]$peakWorkingSet=0;[long]$minFree=[long]::MaxValue
        $watch=[Diagnostics.Stopwatch]::StartNew()
        try {
            $start=[Diagnostics.ProcessStartInfo]::new([IO.Path]::GetFullPath($Executable));$start.UseShellExecute=$false;$start.CreateNoWindow=$true;$start.RedirectStandardInput=$true;$start.RedirectStandardOutput=$true;$start.RedirectStandardError=$true
            foreach($arg in @('generate',$Model,'--config',$Config,'--tokenizer',$Tokenizer,'--prompt',$task.prompt,'--backend','gpu-hybrid','--kv-cache','int8','--max-tokens','128','--temperature','0','--chat','--json')){$start.ArgumentList.Add($arg)}
            $process=[Diagnostics.Process]::Start($start);$process.StandardInput.Close()
            $stdout=$process.StandardOutput.BaseStream.CopyToAsync($outStream);$stderr=$process.StandardError.BaseStream.CopyToAsync($errStream)
            while(!$process.WaitForExit(1000)){
                try{$process.Refresh();$peakWorkingSet=[Math]::Max($peakWorkingSet,$process.WorkingSet64)}catch{}
                if($IsWindows){$free=[long](Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1024;$minFree=[Math]::Min($minFree,$free);if($free -lt 6GB){$failure='RAM safety floor crossed'}}
                if($watch.Elapsed.TotalSeconds -gt $TimeoutSeconds){$failure='case timeout'}
                if($outStream.Length -gt 4MB -or $errStream.Length -gt 8MB){$failure='native evidence file bound exceeded'}
                if($failure){$process.Kill($true);$process.WaitForExit();break}
            }
            $stdout.GetAwaiter().GetResult();$stderr.GetAwaiter().GetResult();$outStream.Flush($true);$errStream.Flush($true)
        }catch{
            if($process -and !$process.HasExited){$process.Kill($true);$process.WaitForExit()}
            throw
        }finally{$outStream.Dispose();$errStream.Dispose()}
        if($failure -or !$process -or $process.ExitCode -ne 0){throw "MICRO $($task.id) failed/interrupted ($failure); preserve attempt and resume into a fresh directory"}
        if((Get-Item -LiteralPath $errPath).Length -gt 8MB){throw 'Native stderr exceeds evidence bound'}
        $native=Read-Json $outPath
        Assert-Native $native $task $Model $eosIds $original.vocab_size $allowLegacy
        $rawPath=Join-Path $attempt 'response.txt';Write-NewText $rawPath $native.generated_text
        $relative=Split-Path $attempt -Leaf
        $files=@(foreach($name in @('prompt.txt','native.json','native-stderr.txt','response.txt')){$p=Join-Path $attempt $name;[ordered]@{path="$relative/$name";bytes=(Get-Item -LiteralPath $p).Length;sha256=(Get-Sha $p)}})
        $record=[ordered]@{id=$task.id;category=$task.category;run_identity_sha256=$identity;native_exit_code=$process.ExitCode;score=(Get-Score $native $task $eosIds $allowLegacy);generated_tokens=$native.generated_tokens;prompt_tokens=$native.prompt_tokens;native_elapsed_ms=$native.elapsed_ms;native_tokens_per_second=$native.tokens_per_second;native_prefill_ms=$native.prefill_ms;native_time_to_first_token_ms=$native.time_to_first_token_ms;native_decode_ms=$native.decode_ms;native_decode_tokens_per_second=$native.decode_tokens_per_second;process_wall_ms=$watch.Elapsed.TotalMilliseconds;sampled_peak_process_working_set_bytes=$peakWorkingSet;sampled_minimum_free_ram_bytes=$(if($minFree -eq [long]::MaxValue){$null}else{$minFree});memory_measurement='approximately one-second process samples, not dedicated VRAM or an exact allocation peak';actual_backend_residency='not emitted by native generate JSON; consult matched primary benchmark telemetry separately';native_json_file="$relative/native.json";raw_response_file="$relative/response.txt";prompt_file="$relative/prompt.txt";files=$files}
        Write-NewText $completed (New-JsonText $record);$results+=$record
        Write-Output "$Representation $($task.id): scored=$($record.score.scored), pass=$($record.score.passed), tokens=$($native.generated_tokens)"
    }
    foreach($pair in @(@($Executable,$settings.executable_sha256),@($Model,$manifest.qmf_sha256),@($Config,$settings.config_sha256),@($Tokenizer,$settings.tokenizer_sha256),@($SourceCheckpoint,$manifest.source_checkpoint_sha256),@($SourceProvenance,$manifest.source_provenance_sha256),@($Suite,$FrozenSuiteSha))){if((Get-Sha $pair[0]) -cne $pair[1]){throw 'Input identity changed during the run; preserve evidence for review'}}
    $summary=[ordered]@{suite=$spec.suite_id;source_model=$source.model;representation=$Representation;run_identity_sha256=$identity;objective_passed=@($results|Where-Object {$_.score.passed -eq $true}).Count;objective_total=10;unscored_total=2;cases=$results;study_design=$spec.study_design;limitations=$spec.scoring;completed_at=[DateTimeOffset]::Now.ToString('o')}
    $stem='summary-'+[Guid]::NewGuid().ToString('N');Write-NewText (Join-Path $OutputDirectory "$stem.json") (New-JsonText $summary)
    $csv=$results|Select-Object id,category,@{n='scored';e={$_.score.scored}},@{n='passed';e={$_.score.passed}},@{n='generation_complete';e={$_.score.generation_complete}},generated_tokens,prompt_tokens,native_elapsed_ms,native_prefill_ms,native_time_to_first_token_ms,native_decode_ms,native_decode_tokens_per_second|ConvertTo-Csv -NoTypeInformation
    Write-NewText (Join-Path $OutputDirectory "$stem.csv") (($csv -join "`n")+"`n")
}finally{$lease.Dispose()}

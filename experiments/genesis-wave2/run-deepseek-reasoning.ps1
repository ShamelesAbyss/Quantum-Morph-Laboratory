# Requires PowerShell 7 / .NET. Native sequential inference; no generated code is executed.
[CmdletBinding()]
param(
    [switch]$SelfTest,
    [string]$Executable,
    [string]$Model,
    [string]$Config,
    [string]$Tokenizer,
    [string]$OutputDirectory,
    [string]$Representation,
    [string]$Suite = "$PSScriptRoot/deepseek-reasoning-suite-v1.json",
    [ValidateRange(128,16384)][int]$MaxTokens = 4096,
    [ValidateRange(512,131072)][int]$RequiredContext = 8192,
    [ValidateSet('cpu','gpu-hybrid','gpu')][string]$Backend = 'gpu-hybrid',
    [ValidateRange(60,14400)][int]$TimeoutSeconds = 5400
)
$ErrorActionPreference='Stop'

function Get-Sha256([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() }
function Write-NewUtf8([string]$Path,[string]$Text) {
    $bytes=[Text.Encoding]::UTF8.GetBytes($Text)
    $stream=[IO.File]::Open($Path,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
    try { $stream.Write($bytes) } finally { $stream.Dispose() }
}
function Get-NativeGenerateArguments([string]$ModelPath,[string]$ConfigPath,[string]$TokenizerPath,[string]$PromptText,[string]$BackendName,[int]$TokenBudget) {
    # ArgumentList receives literal strings, never shell-interpolated text.
    return @('generate',$ModelPath,'--config',$ConfigPath,'--tokenizer',$TokenizerPath,'--prompt',$PromptText,'--backend',$BackendName,'--kv-cache','int8','--max-tokens',[string]$TokenBudget,'--temperature','0','--chat','--json')
}
function Compare-StrictJsonObject([string]$Text,$Expected) {
    $actual=$null;$wanted=$null
    try {
        $actual=[Text.Json.JsonDocument]::Parse($Text)
        $wanted=[Text.Json.JsonDocument]::Parse(($Expected|ConvertTo-Json -Depth 5 -Compress))
        if($actual.RootElement.ValueKind -ne [Text.Json.JsonValueKind]::Object){return $false}
        $seen=[Collections.Generic.Dictionary[string,Text.Json.JsonElement]]::new([StringComparer]::Ordinal)
        foreach($property in $actual.RootElement.EnumerateObject()) {
            if(!$seen.TryAdd($property.Name,$property.Value)){return $false}
        }
        $properties=@($wanted.RootElement.EnumerateObject())
        if($seen.Count -ne $properties.Count){return $false}
        foreach($property in $properties) {
            if(!$seen.ContainsKey($property.Name)){return $false}
            $value=$seen[$property.Name];$expectedValue=$property.Value
            if($value.ValueKind -ne $expectedValue.ValueKind){return $false}
            switch($expectedValue.ValueKind) {
                'String' { if($value.GetString() -cne $expectedValue.GetString()){return $false} }
                'Number' {
                    [long]$left=0;[long]$right=0
                    if(!$value.TryGetInt64([ref]$left) -or !$expectedValue.TryGetInt64([ref]$right) -or $left -ne $right){return $false}
                }
                'True' { }
                'False' { }
                default { return $false } # This v1 contract deliberately supports shallow primitive objects only.
            }
        }
        return $true
    } catch { return $false } finally {
        if($actual){$actual.Dispose()};if($wanted){$wanted.Dispose()}
    }
}
function Get-ReasoningTokenAccounting($Native,[long]$OpenTokenId,[long]$CloseTokenId,[long[]]$EosTokenIds) {
    if($null -eq $Native.generated_token_ids -or $null -eq $Native.prompt_token_ids){throw 'Native executable lacks actual token-ID telemetry'}
    [long[]]$ids=@($Native.generated_token_ids);[long[]]$promptIds=@($Native.prompt_token_ids)
    if($ids.Count -ne $Native.generated_tokens -or $promptIds.Count -ne $Native.prompt_tokens){throw 'Actual token ID/count mismatch'}
    $prefilled=[regex]::IsMatch($Native.formatted_prompt,'<think>\s*\z')
    $lastPromptOpen=[Array]::LastIndexOf($promptIds,$OpenTokenId)
    $lastPromptClose=[Array]::LastIndexOf($promptIds,$CloseTokenId)
    if($prefilled -and ($lastPromptOpen -lt 0 -or $lastPromptClose -gt $lastPromptOpen)){throw 'Formatted reasoning prefill is inconsistent with actual prompt IDs'}
    $opens=@();$closes=@();$eos=0
    for($index=0;$index -lt $ids.Count;$index++) {
        if($ids[$index] -eq $OpenTokenId){$opens+=$index}
        elseif($ids[$index] -eq $CloseTokenId){$closes+=$index}
        elseif($ids[$index] -in $EosTokenIds){$eos++;if($index -ne $ids.Count-1){throw 'Nonterminal EOS ID in native generation'}}
    }
    if($Native.finish_reason -ceq 'eos_token' -and ($ids.Count -eq 0 -or $ids[-1] -notin $EosTokenIds)){throw 'Native EOS finish does not match pinned EOS IDs'}
    $started=$prefilled -or $opens.Count -gt 0
    $malformed=($opens.Count -gt $(if($prefilled){0}else{1}) -or $closes.Count -gt 1 -or (!$started -and $closes.Count -gt 0))
    if(!$prefilled -and $opens.Count -eq 1 -and $closes.Count -eq 1 -and $closes[0] -lt $opens[0]){$malformed=$true}
    $closed=$started -and $closes.Count -eq 1 -and !$malformed
    $reasoning=0;$final=0;$unclassified=0
    for($index=0;$index -lt $ids.Count;$index++) {
        if($ids[$index] -eq $OpenTokenId -or $ids[$index] -eq $CloseTokenId -or $ids[$index] -in $EosTokenIds){continue}
        if($malformed){$unclassified++;continue}
        if(!$started){$final++;continue}
        $afterOpen=$prefilled -or $index -gt $opens[0]
        if($afterOpen -and (!$closed -or $index -lt $closes[0])){$reasoning++}
        elseif($closed -and $index -gt $closes[0]){$final++}
        else {$unclassified++}
    }
    $markers=$opens.Count+$closes.Count
    if($reasoning+$final+$unclassified+$markers+$eos -ne $ids.Count){throw 'Token accounting does not conserve generated IDs'}
    $content=$reasoning+$final
    [pscustomobject]@{
        reasoning_tokens=$(if($malformed){$null}else{$reasoning});final_region_tokens=$(if($malformed){$null}else{$final});
        unclassified_tokens=$unclassified;reasoning_marker_tokens=$markers;eos_tokens=$eos;total_generated_tokens=$ids.Count;
        prompt_prefills_reasoning=$prefilled;reasoning_started=$started;reasoning_complete=(!$started -or $closed);
        premature_reasoning_termination=($started -and !$closed);malformed_reasoning_token_sequence=$malformed;
        generation_complete=($Native.finish_reason -ceq 'eos_token');finish_reason=$Native.finish_reason;
        reasoning_fraction_of_content_tokens=$(if(!$malformed -and $content -gt 0){$reasoning/[double]$content}else{$null});
        convention='Actual generated IDs only. Excludes <think>, </think> and pinned EOS IDs from content counts; inherited prompt opening/newline is not generated. Final region includes final wrappers/formatting, not just answer payload. Malformed marker sequences remain unclassified.'
    }
}
function Test-FinalAnswer([string]$Text,[string]$FormattedPrompt,$Task) {
    $prefilled=[regex]::IsMatch($FormattedPrompt,'<think>\s*\z')
    $opens=[regex]::Matches($Text,'<think>').Count
    $closes=[regex]::Matches($Text,'</think>').Count
    $reasoning='';$finalRegion=$Text;$markerStatus='no_observed_reasoning_markers';$valid=$true
    if($prefilled) {
        if($opens -ne 0 -or $closes -ne 1){$valid=$false;$markerStatus='unfinished_or_malformed_prefilled_reasoning'}
        else {$index=$Text.IndexOf('</think>',[StringComparison]::Ordinal);$reasoning=$Text.Substring(0,$index);$finalRegion=$Text.Substring($index+8);$markerStatus='completed_prefilled_reasoning'}
    } elseif($opens -gt 0 -or $closes -gt 0) {
        $match=[regex]::Match($Text,'\A\s*<think>([\s\S]*?)</think>([\s\S]*)\z')
        if($opens -ne 1 -or $closes -ne 1 -or !$match.Success){$valid=$false;$markerStatus='unfinished_or_malformed_generated_reasoning'}
        else {$reasoning=$match.Groups[1].Value;$finalRegion=$match.Groups[2].Value;$markerStatus='completed_generated_reasoning'}
    }
    # Case variants or loose XML-like markers must not hide an unfinished reasoning span.
    if([regex]::Matches($Text,'(?i)</?think\b').Count -ne $opens+$closes){$valid=$false;$markerStatus='noncanonical_reasoning_marker'}
    $finals=[regex]::Matches($finalRegion,'<final>([\s\S]*?)</final>')
    $answer=$null;$contract=$false
    if($valid -and $finals.Count -eq 1 -and [regex]::Matches($Text,'<final>').Count -eq 1 -and [regex]::Matches($Text,'</final>').Count -eq 1) {
        $match=$finals[0];$prefix=$finalRegion.Substring(0,$match.Index);$suffix=$finalRegion.Substring($match.Index+$match.Length)
        # Reasoning prose may precede the block outside think, but code fences and later text cannot wrap it.
        if([string]::IsNullOrWhiteSpace($suffix) -and !$prefix.Contains('```')) {$contract=$true;$answer=$match.Groups[1].Value.Trim()}
    }
    $correct=$false
    if($contract) {
        switch($Task.checker) {
            'exact' { $correct=$answer -ceq [string]$Task.expected }
            'json_object' { $correct=Compare-StrictJsonObject $answer $Task.expected }
            default { throw "Unknown checker: $($Task.checker)" }
        }
    }
    $lines=@($Text -split '\r?\n'|ForEach-Object {$_.Trim()}|Where-Object {$_.Length -ge 16})
    $repeated=@($lines|Group-Object -CaseSensitive|Where-Object Count -ge 4).Count -gt 0
    [pscustomobject]@{
        passed=$correct;final_contract_valid=$contract;final_answer=$answer;
        reasoning_marker_status=$markerStatus;prompt_prefills_reasoning=$prefilled;
        observed_reasoning_utf8_bytes=[Text.Encoding]::UTF8.GetByteCount($reasoning);
        observed_reasoning_utf16_code_units=$reasoning.Length;
        reasoning_tokens=$null;reasoning_token_measurement='filled from actual token-ID accounting during native execution; text-only replay cannot infer token counts';
        repeated_line_flag=$repeated
    }
}

if($SelfTest) {
    $literalModel='D:/model with spaces/weight;$literal.qmf';$literalPrompt='Keep spaces ; $() "quotes" & <text> exactly.'
    $arguments=@(Get-NativeGenerateArguments $literalModel 'config path.json' 'tokenizer path.json' $literalPrompt 'gpu-hybrid' 4096)
    if($arguments[0] -cne 'generate' -or $arguments[1] -cne $literalModel -or $arguments[7] -cne $literalPrompt -or $arguments.Count -ne 18){throw 'Native argument builder omitted generate or changed literal arguments'}
    $task=[pscustomobject]@{checker='exact';expected='254'}
    $tests=@(
        @('<final>254</final>','', $true),
        @('<think>254</think><final>255</final>','',$false),
        @('<think>reason<final>254</final>','',$false),
        @('reason</think><final>254</final>',('assistant<think>'+"`n"),$true),
        @('<final>254</final>',('assistant<think>'+"`n"),$false),
        @('<final>254</final> then 255','',$false),
        @('<final>254</final><final>255</final>','',$false),
        @(('```xml'+"`n"+'<final>254</final>'+"`n"+'```'),'',$false),
        @('<final>254 is the answer</final>','',$false),
        @('<think>reason</think><final>254</final>','',$true),
        @('<THINK>reason<final>254</final>','',$false),
        @('<think >reason<final>254</final>','',$false),
        @('<think>reason</think><THINK>unfinished<final>254</final>','',$false)
    )
    foreach($test in $tests){$result=Test-FinalAnswer $test[0] $test[1] $task;if($result.passed -ne $test[2]){throw "Checker self-test failed: $($test[0])"}}
    $jsonTask=[pscustomobject]@{checker='json_object';expected=[pscustomobject]@{gcd=42;lcm=252}}
    foreach($sample in @(@('{"lcm":252,"gcd":42}',$true),@('{"gcd":42,"lcm":253}',$false),@('{"gcd":42,"gcd":1,"lcm":252}',$false),@('{"gcd":"42","lcm":252}',$false),@('{"gcd":42,"lcm":252,"extra":0}',$false),@('{"gcd":42.0,"lcm":252}',$false))) {
        $result=Test-FinalAnswer ('<final>'+$sample[0]+'</final>') '' $jsonTask
        if($result.passed -ne $sample[1]){throw "JSON checker self-test failed: $($sample[0])"}
    }
    $spec=Get-Content -LiteralPath $Suite -Raw|ConvertFrom-Json
    if($spec.tasks.Count -ne 12 -or @($spec.tasks.id|Select-Object -Unique).Count -ne 12){throw 'Invalid suite task IDs'}
    if((120+35-28+70-41+19-35-17+36-52) -ne [int]($spec.tasks|Where-Object id -eq 'R11').expected){throw 'Warehouse oracle mismatch'}
    $native=[pscustomobject]@{formatted_prompt="assistant<think>`n";prompt_token_ids=@(10,100,198);prompt_tokens=3;generated_token_ids=@(21,22,101,31,32,99);generated_tokens=6;finish_reason='eos_token'}
    $account=Get-ReasoningTokenAccounting $native 100 101 @(99)
    if($account.reasoning_tokens -ne 2 -or $account.final_region_tokens -ne 2 -or $account.reasoning_marker_tokens -ne 1 -or $account.eos_tokens -ne 1 -or !$account.reasoning_complete){throw 'Prefilled token accounting failed'}
    $native.formatted_prompt='assistant';$native.prompt_token_ids=@(10,11,12);$native.generated_token_ids=@(100,21,22,101,31,99)
    $account=Get-ReasoningTokenAccounting $native 100 101 @(99)
    if($account.reasoning_tokens -ne 2 -or $account.final_region_tokens -ne 1 -or $account.reasoning_marker_tokens -ne 2){throw 'Generated-open token accounting failed'}
    $native.formatted_prompt="assistant<think>`n";$native.prompt_token_ids=@(10,100,198);$native.generated_token_ids=@(21,22,23);$native.generated_tokens=3;$native.finish_reason='max_tokens'
    $account=Get-ReasoningTokenAccounting $native 100 101 @(99)
    if($account.reasoning_complete -or !$account.premature_reasoning_termination -or $account.reasoning_tokens -ne 3 -or $account.final_region_tokens -ne 0){throw 'Capped reasoning accounting failed'}
    $native.generated_token_ids=@(100,21,101);$account=Get-ReasoningTokenAccounting $native 100 101 @(99)
    if(!$account.malformed_reasoning_token_sequence -or $null -ne $account.reasoning_tokens){throw 'Nested reasoning was incorrectly classified'}
    $native.generated_tokens=4;$rejected=$false
    try {$null=Get-ReasoningTokenAccounting $native 100 101 @(99)}catch {$rejected=$true}
    if(!$rejected){throw 'Token count mismatch not rejected'}
    Write-Output '19 final-answer checks, five token-accounting checks, literal native argument-builder and suite/oracle checks passed; no inference performed.'
    return
}

foreach($parameter in @('Executable','Model','Config','Tokenizer','OutputDirectory','Representation')) {
    if([string]::IsNullOrWhiteSpace((Get-Variable $parameter -ValueOnly))){throw "Required parameter missing: $parameter"}
}
if($PSVersionTable.PSVersion.Major -lt 7){throw 'PowerShell 7 is required'}
$spec=Get-Content -LiteralPath $Suite -Raw|ConvertFrom-Json
if($spec.suite_id -cne 'divergence-reasoning-v1' -or $spec.tasks.Count -ne 12){throw 'Unexpected suite'}
$configData=Get-Content -LiteralPath $Config -Raw|ConvertFrom-Json
if($configData.max_position_embeddings -ne $RequiredContext -or $MaxTokens -ge $RequiredContext){throw 'Derived configuration context must equal declared context and exceed generation budget'}
$tokenizerData=Get-Content -LiteralPath $Tokenizer -Raw|ConvertFrom-Json
$openEntries=@($tokenizerData.added_tokens|Where-Object {$_.content -ceq '<think>'})
$closeEntries=@($tokenizerData.added_tokens|Where-Object {$_.content -ceq '</think>'})
if($openEntries.Count -ne 1 -or $closeEntries.Count -ne 1){throw 'Pinned tokenizer must identify unique think marker IDs'}
[long]$openTokenId=$openEntries[0].id;[long]$closeTokenId=$closeEntries[0].id
if($openTokenId -lt 0 -or $closeTokenId -lt 0 -or $openTokenId -eq $closeTokenId -or $null -eq $configData.eos_token_id){throw 'Invalid pinned reasoning/EOS token identities'}
[long[]]$eosTokenIds=@($configData.eos_token_id)
if($eosTokenIds.Count -eq 0 -or @($eosTokenIds|Where-Object {$_ -lt 0}).Count){throw 'Pinned configuration has no valid EOS identity'}
if($openTokenId -in $eosTokenIds -or $closeTokenId -in $eosTokenIds){throw 'Reasoning marker overlaps EOS identity'}
foreach($eosId in $eosTokenIds){if(@($tokenizerData.added_tokens|Where-Object {$_.id -eq $eosId}).Count -ne 1){throw 'EOS identity absent/ambiguous in original tokenizer added tokens'}}
$env:RAYON_NUM_THREADS='10'
if($IsWindows){(Get-Process -Id $PID).ProcessorAffinity=[IntPtr]1023}
$settings=[ordered]@{suite_sha256=Get-Sha256 $Suite;runner_sha256=Get-Sha256 $PSCommandPath;executable_sha256=Get-Sha256 $Executable;config_sha256=Get-Sha256 $Config;tokenizer_sha256=Get-Sha256 $Tokenizer;max_generated_tokens=$MaxTokens;required_config_context=$RequiredContext;backend=$Backend;kv_cache='int8';temperature=0;chat=$true;rayon_threads=10;logical_cpu_affinity_mask=1023}
$manifest=[ordered]@{suite=$spec.suite_id;representation=$Representation;qmf_sha256=Get-Sha256 $Model;qmf_bytes=(Get-Item -LiteralPath $Model).Length;settings=$settings}
$serialized=$manifest|ConvertTo-Json -Depth 12
New-Item -ItemType Directory -Path $OutputDirectory -Force|Out-Null
$manifestPath=Join-Path $OutputDirectory 'run-manifest.json'
if(Test-Path -LiteralPath $manifestPath){if((Get-Content -LiteralPath $manifestPath -Raw).Trim() -cne $serialized.Trim()){throw 'Resume identity/settings differ; use a new output namespace'}}
else {Write-NewUtf8 $manifestPath ($serialized+"`n")}
$results=@()
foreach($task in $spec.tasks) {
    if($task.id -notmatch '\AR\d{2}\z'){throw 'Unsafe task ID'}
    $caseDirectory=Join-Path $OutputDirectory $task.id
    New-Item -ItemType Directory -Path $caseDirectory -Force|Out-Null
    $completed=Join-Path $caseDirectory 'completed.json'
    if(Test-Path -LiteralPath $completed) {
        $prior=Get-Content -LiteralPath $completed -Raw|ConvertFrom-Json
        if($prior.raw_response_file -cnotmatch '\Aattempt-\d{4}/response\.txt\z' -or $prior.native_json_file -cnotmatch '\Aattempt-\d{4}/native\.json\z'){throw 'Unsafe completed evidence path'}
        foreach($file in @('raw_response_file','native_json_file')){if((Get-Sha256 (Join-Path $caseDirectory $prior.$file)) -cne $prior.($file+'_sha256')){throw 'Completed evidence hash mismatch'}}
        $native=Get-Content -LiteralPath (Join-Path $caseDirectory $prior.native_json_file) -Raw|ConvertFrom-Json
        $replay=Test-FinalAnswer $native.generated_text $native.formatted_prompt $task
        $tokenReplay=Get-ReasoningTokenAccounting $native $openTokenId $closeTokenId $eosTokenIds
        if($tokenReplay.premature_reasoning_termination -or $tokenReplay.malformed_reasoning_token_sequence){$replay.passed=$false}
        if($replay.passed -ne $prior.score.passed -or $replay.final_contract_valid -ne $prior.score.final_contract_valid -or $replay.reasoning_marker_status -cne $prior.score.reasoning_marker_status -or $native.generated_tokens -ne $prior.generated_tokens){throw 'Completed case score/metrics disagree with offline replay'}
        if(($tokenReplay|ConvertTo-Json -Compress -Depth 10) -cne ($prior.token_accounting|ConvertTo-Json -Compress -Depth 10)){throw 'Completed token accounting differs from actual-ID replay'}
        $results+=$prior;continue
    }
    if($IsWindows -and ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1024 -lt 6GB)){throw 'Free RAM below six GiB preflight floor'}
    $attempt=1
    do {$attemptDirectory=Join-Path $caseDirectory ('attempt-{0:D4}' -f $attempt);$attempt++} while(Test-Path -LiteralPath $attemptDirectory)
    New-Item -ItemType Directory -Path $attemptDirectory|Out-Null
    $prompt=$task.prompt+"`n`n"+$spec.answer_contract
    Write-NewUtf8 (Join-Path $attemptDirectory 'prompt.txt') $prompt
    $start=[Diagnostics.ProcessStartInfo]::new([IO.Path]::GetFullPath($Executable))
    $start.UseShellExecute=$false;$start.CreateNoWindow=$true;$start.RedirectStandardOutput=$true;$start.RedirectStandardError=$true
    $start.StandardOutputEncoding=[Text.UTF8Encoding]::new($false);$start.StandardErrorEncoding=[Text.UTF8Encoding]::new($false)
    foreach($arg in (Get-NativeGenerateArguments $Model $Config $Tokenizer $prompt $Backend $MaxTokens)){$start.ArgumentList.Add($arg)}
    $process=[Diagnostics.Process]::Start($start)
    $stdout=$process.StandardOutput.ReadToEndAsync();$stderr=$process.StandardError.ReadToEndAsync()
    $watch=[Diagnostics.Stopwatch]::StartNew();$failureReason=$null
    [long]$peakWorkingSet=0;[long]$minFreeRam=[long]::MaxValue
    while(!$process.WaitForExit(1000)) {
        $process.Refresh();$peakWorkingSet=[Math]::Max($peakWorkingSet,$process.WorkingSet64)
        if($IsWindows){$freeRam=[long](Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory*1024;$minFreeRam=[Math]::Min($minFreeRam,$freeRam);if($freeRam -lt 6GB){$failureReason='free RAM safety floor crossed'}}
        if($watch.Elapsed.TotalSeconds -gt $TimeoutSeconds){$failureReason='case timeout'}
        if($failureReason){$process.Kill($true);$process.WaitForExit();break}
    }
    $out=$stdout.GetAwaiter().GetResult();$err=$stderr.GetAwaiter().GetResult()
    Write-NewUtf8 (Join-Path $attemptDirectory 'native.json') $out
    Write-NewUtf8 (Join-Path $attemptDirectory 'native-stderr.txt') $err
    if($failureReason -or $process.ExitCode -ne 0){throw "Native case $($task.id) interrupted/failed ($failureReason); logs preserved, resume uses a fresh attempt"}
    if([Text.Encoding]::UTF8.GetByteCount($out) -gt 4MB){throw 'Native JSON exceeds evidence size limit'}
    $native=$out|ConvertFrom-Json
    if($native.generated_text -isnot [string] -or $native.formatted_prompt -isnot [string] -or $native.generated_tokens -lt 0 -or $native.generated_tokens -gt $MaxTokens -or $native.prompt_tokens+$native.generated_tokens -gt $RequiredContext -or ![double]::IsFinite([double]$native.elapsed_ms) -or ![double]::IsFinite([double]$native.tokens_per_second)){throw 'Native output fields/budget invalid'}
    $rawPath=Join-Path $attemptDirectory 'response.txt';Write-NewUtf8 $rawPath $native.generated_text
    $score=Test-FinalAnswer $native.generated_text $native.formatted_prompt $task
    $tokenAccounting=Get-ReasoningTokenAccounting $native $openTokenId $closeTokenId $eosTokenIds
    $score.reasoning_tokens=$tokenAccounting.reasoning_tokens
    $score.reasoning_token_measurement='exact generated token IDs; marker/EOS-excluded content convention in token_accounting'
    if($tokenAccounting.premature_reasoning_termination -or $tokenAccounting.malformed_reasoning_token_sequence){$score.passed=$false}
    $relative=Split-Path $attemptDirectory -Leaf
    $record=[ordered]@{id=$task.id;category=$task.category;score=$score;token_accounting=$tokenAccounting;generated_tokens=$native.generated_tokens;prompt_tokens=$native.prompt_tokens;native_elapsed_ms=$native.elapsed_ms;native_tokens_per_second=$native.tokens_per_second;native_prefill_ms=$native.prefill_ms;native_time_to_first_token_ms=$native.time_to_first_token_ms;native_decode_ms=$native.decode_ms;native_decode_tokens_per_second=$native.decode_tokens_per_second;generation_budget_reached=($native.generated_tokens -eq $MaxTokens);finish_reason=$native.finish_reason;sampled_peak_process_working_set_bytes=$peakWorkingSet;sampled_minimum_system_free_ram_bytes=$(if($minFreeRam -eq [long]::MaxValue){$null}else{$minFreeRam});memory_sampling='approximately one second; process working set is not total system allocation or dedicated VRAM';raw_response_file="$relative/response.txt";raw_response_file_sha256=Get-Sha256 $rawPath;native_json_file="$relative/native.json";native_json_file_sha256=Get-Sha256 (Join-Path $attemptDirectory 'native.json')}
    Write-NewUtf8 $completed (($record|ConvertTo-Json -Depth 15)+"`n")
    $results+=[pscustomobject]$record
    Write-Output "$Representation $($task.id): final_answer_pass=$($score.passed), tokens=$($native.generated_tokens), markers=$($score.reasoning_marker_status)"
}
$summary=[ordered]@{suite=$spec.suite_id;representation=$Representation;cases=$results;passed=@($results|Where-Object {$_.score.passed}).Count;total=$results.Count;token_accounting='exact per-case actual token IDs, excluding reasoning markers and pinned EOS; malformed sequences remain unclassified';limitations=$spec.scoring;settings=$settings;completed_at=[DateTimeOffset]::Now.ToString('o')}
Write-NewUtf8 (Join-Path $OutputDirectory ('summary-'+[DateTimeOffset]::Now.ToUnixTimeMilliseconds()+'.json')) (($summary|ConvertTo-Json -Depth 20)+"`n")
$results|Select-Object id,category,@{n='passed';e={$_.score.passed}},generated_tokens,prompt_tokens,@{n='reasoning_tokens';e={$_.token_accounting.reasoning_tokens}},@{n='final_region_tokens';e={$_.token_accounting.final_region_tokens}},@{n='reasoning_complete';e={$_.token_accounting.reasoning_complete}},generation_budget_reached,finish_reason,native_elapsed_ms,native_prefill_ms,native_time_to_first_token_ms,native_decode_ms,native_tokens_per_second,native_decode_tokens_per_second|Export-Csv (Join-Path $OutputDirectory ('summary-'+[DateTimeOffset]::Now.ToUnixTimeMilliseconds()+'.csv')) -NoTypeInformation

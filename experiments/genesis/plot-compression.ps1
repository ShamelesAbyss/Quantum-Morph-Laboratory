# Optional documentation-only renderer using Windows' built-in .NET Charting.
# No application/runtime dependency; the committed PNG is portable.
param([string]$Repository='D:/QML-GENESIS/repository')
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms.DataVisualization
$chart=New-Object System.Windows.Forms.DataVisualization.Charting.Chart
$chart.Width=1600;$chart.Height=850
$chart.BackColor=[Drawing.ColorTranslator]::FromHtml('#100c20')
$area=New-Object System.Windows.Forms.DataVisualization.Charting.ChartArea 'sizes'
$area.BackColor=$chart.BackColor
foreach($axis in @($area.AxisX,$area.AxisY)){$axis.LabelStyle.ForeColor=[Drawing.Color]::White;$axis.TitleForeColor=[Drawing.Color]::White;$axis.LineColor=[Drawing.Color]::Gray;$axis.MajorGrid.LineColor=[Drawing.ColorTranslator]::FromHtml('#343044');$axis.LabelStyle.Font=New-Object Drawing.Font('Segoe UI',14)}
$area.AxisY.Minimum=0;$area.AxisY.Maximum=3200;$area.AxisY.Interval=800;$area.AxisY.Title='Complete QMF container (MiB)'
$area.AxisX.IsReversed=$true;$area.Position.X=2;$area.Position.Y=18;$area.Position.Width=94;$area.Position.Height=63
$chart.ChartAreas.Add($area)
$series=New-Object System.Windows.Forms.DataVisualization.Charting.Series 'Complete bytes'
$series.ChartType=[System.Windows.Forms.DataVisualization.Charting.SeriesChartType]::Bar
$series.IsValueShownAsLabel=$true;$series.LabelFormat='N1';$series.LabelForeColor=[Drawing.Color]::White;$series.Font=New-Object Drawing.Font('Segoe UI',15,[Drawing.FontStyle]::Bold)
$names=@('BF16 control','INT3 general','QMR-275 general','QMR-275 LaTeX','QMR-300 general')
$bytes=@(3087774447,627748445,530650960,530649762,578893650)
$colors=@('#8b95ac','#34d8ed','#a87bfa','#d5adff','#e7ad62')
for($i=0;$i -lt $names.Count;$i++){$index=$series.Points.AddXY($names[$i],$bytes[$i]/1MB);$series.Points[$index].Color=[Drawing.ColorTranslator]::FromHtml($colors[$i])}
$chart.Series.Add($series)
foreach($item in @(@('PROJECT GENESIS | Qwen2.5-Coder-1.5B',26),@('Measured serialized sizes; all four compressed containers are below one GiB.',16))){$t=$chart.Titles.Add($item[0]);$t.ForeColor=[Drawing.Color]::White;$t.Font=New-Object Drawing.Font('Segoe UI',$item[1],[Drawing.FontStyle]::Bold)}
foreach($line in @('TITAN / CHIMERA (n=12 each): BF16 8/7 | INT3 7/7 | QMR-275 general 5/4 | QMR-275 LaTeX 5/3 | QMR-300 7/6','One greedy pass; Windows 11, i9-14900HX, RTX 4070 Laptop/Vulkan, WGPU Hybrid, INT8 KV, context 2048, max 1024 tokens.','Native checker proxies are not mathematical correctness or retained intelligence. General/LaTeX calibration budgets: 196/53 tokens.')){$t=$chart.Titles.Add($line);$t.Docking=[System.Windows.Forms.DataVisualization.Charting.Docking]::Bottom;$t.ForeColor=[Drawing.ColorTranslator]::FromHtml('#c9bddb');$t.Font=New-Object Drawing.Font('Segoe UI',12)}
$chart.SaveImage((Join-Path $Repository 'assets/charts/chart-genesis-coder15.png'),[System.Windows.Forms.DataVisualization.Charting.ChartImageFormat]::Png)
$chart.Dispose()

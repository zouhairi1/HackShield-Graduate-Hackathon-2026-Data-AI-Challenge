# Builds the VeriClaim report (LaTeX -> PDF). Requires pdflatex (MiKTeX or TeX Live).
#
#   .\build.ps1 -EmailOmar "x@y" -EmailLina "z@w"
#
# The organisers require the team e-mails in the report table, so the delivered PDF
# (report/VeriClaim-Rapport-Elevate.pdf) contains them. They are passed as parameters and written
# to a temporary emails.tex (git-ignored, deleted after the build): they never live in the LaTeX source.
# Without parameters, a draft without e-mails is built.
param(
    [string]$EmailOmar = "",
    [string]$EmailLina = ""
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$job = "VeriClaim-Rapport-Elevate"

if ($EmailOmar -and $EmailLina) {
    @"
\newcommand{\emailOmar}{\href{mailto:$EmailOmar}{$EmailOmar}}
\newcommand{\emailLina}{\href{mailto:$EmailLina}{$EmailLina}}
"@ | Set-Content -Encoding ascii emails.tex
} else {
    Write-Warning "No e-mails given: building a draft without the e-mail column."
    if (Test-Path emails.tex) { Remove-Item -Force emails.tex }
}
try {
    foreach ($pass in 1, 2) {   # 2 passes: table of contents
        pdflatex -interaction=nonstopmode -halt-on-error "-jobname=$job" rapport.tex | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "pdflatex failed, see $job.log" }
    }
} finally {
    if (Test-Path emails.tex) { Remove-Item -Force emails.tex }
}
Remove-Item -Force -ErrorAction SilentlyContinue *.aux, *.log, *.out, *.toc
Write-Host "PDF -> report\$job.pdf"

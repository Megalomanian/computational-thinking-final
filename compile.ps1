$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "[1/3] Running Q1 deterministic solver..."
python scripts/q1_deterministic_solver.py

Write-Host "[2/3] Generating vector figures..."
python scripts/generate_figures.py

Write-Host "[3/3] Compiling XeLaTeX report (2 passes)..."
xelatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null
xelatex -interaction=nonstopmode -halt-on-error main.tex | Out-Null

Copy-Item -Path "main.pdf" -Destination "12024242193-朱林立.pdf" -Force
Write-Host "Successfully built main.pdf and 12024242193-朱林立.pdf!"

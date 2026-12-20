#!/bin/bash
# Final chain: rescore -> recompute_judge -> mediation -> analyze -> generated
# tables/macros -> compile PDF twice -> sync audit (no 'pending' macros remain).
set -e
cd "$(dirname "$0")/code"
python3 rescore.py > ../runs/rescore_final.log
if ls ../runs/v4/judge_*.json >/dev/null 2>&1; then
  python3 recompute_judge.py > ../runs/recompute_judge_final.log 2>&1
fi
python3 mediation.py > ../runs/mediation_final.log 2>&1
python3 analyze_v4.py > ../runs/analyze_final.log 2>&1
python3 fill_numbers.py
cd ../report
pdflatex -interaction=nonstopmode report.tex > compile1.log 2>&1 || { tail -20 compile1.log; exit 1; }
bibtex report > compile_bib.log 2>&1 || { tail -20 compile_bib.log; exit 1; }
pdflatex -interaction=nonstopmode report.tex > compile2.log 2>&1 || { tail -20 compile2.log; exit 1; }
pdflatex -interaction=nonstopmode report.tex > compile2.log 2>&1 || { tail -20 compile2.log; exit 1; }
grep -E "^!|Output written" compile2.log | head -5
echo "--- sync audit ---"
if grep -l "textit{pending}" generated/*.tex 2>/dev/null; then
  echo "FAIL: pending macros remain"; exit 1
fi
if grep -qE "\\\\textit\{pending\}" generated/v4numbers.tex; then
  echo "FAIL: pending macros remain in v4numbers.tex"; exit 1
fi
echo "OK: no pending numbers; tex/pdf in sync"

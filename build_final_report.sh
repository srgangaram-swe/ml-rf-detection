#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

pdflatex -interaction=nonstopmode final_project.tex
pdflatex -interaction=nonstopmode final_project.tex

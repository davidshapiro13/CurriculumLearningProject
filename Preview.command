#!/bin/bash
# Double-click in Finder to preview every environment and open the image.
cd "$(dirname "$0")/.." || exit 1
preview_output="CurriculumLearningProject/previews/$(date +%Y%m%d-%H%M%S)-$$"
if .venv/bin/python -m CurriculumLearningProject.preview --output "$preview_output"; then
    open "$preview_output/overview.png"
else
    echo 'Preview failed. See the error above.'
    read -r -p 'Press Return to close.'
fi

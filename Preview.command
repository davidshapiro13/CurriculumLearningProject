#!/bin/bash
# Double-click in Finder to preview every environment and open the image.
project_dir="$(cd "$(dirname "$0")" && pwd)" || exit 1
cd "$project_dir/.." || exit 1
preview_output="$project_dir/previews/$(date +%Y%m%d-%H%M%S)-$$"
if "$project_dir/.venv/bin/python" -m CurriculumLearningProject.preview --output "$preview_output"; then
    open "$preview_output/overview.png"
else
    echo 'Preview failed. See the error above.'
    read -r -p 'Press Return to close.'
fi

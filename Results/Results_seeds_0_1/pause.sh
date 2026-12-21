#!/bin/zsh
# Freeze (SIGSTOP) every process of the Results_seeds_0_1 experiment; resume.sh continues it.
list() { ps -A -o pid=,command= | grep -E "Results_seeds_0_1|parallel_baseline.py" | grep -v -E "grep|caffeinate|zsh|pause.sh|resume.sh" | awk '{print $1}'; }
# Parents first, so no new training or video process starts while pausing.
for p in $(ps -A -o pid=,command= | grep -E "curriculum_experiment run|parallel_baseline.py" | grep -v -E "grep|caffeinate|zsh" | awk '{print $1}'); do kill -STOP $p; done
for p in $(list); do kill -STOP $p; done
echo "Paused: $(list | tr '\n' ' ')"

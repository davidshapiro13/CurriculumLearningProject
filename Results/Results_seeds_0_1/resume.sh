#!/bin/zsh
# Continue (SIGCONT) the frozen Results_seeds_0_1 experiment exactly where it stopped.
list() { ps -A -o pid=,command= | grep -E "Results_seeds_0_1|parallel_baseline.py" | grep -v -E "grep|caffeinate|zsh|pause.sh|resume.sh" | awk '{print $1}'; }
for p in $(list); do kill -CONT $p; done
echo "Resumed: $(list | tr '\n' ' ')"

# Sourced by every non-interactive bash (BASH_ENV). Caps CPU time (all threads together) only for commands the agent
# runs: shells whose parent is the agent process (Pi = node; ld-linux* when Pi runs through the glibc-compat loader).
# Everything those shells start inherits the cap and cannot raise it past the hard limit. Soft 300 s -> SIGXCPU ("CPU
# time limit exceeded", so the agent sees why), hard 305 s -> SIGKILL. Harbor's own execs, including the one that
# launches Pi, are not capped: a cap on Pi itself would end a long session after 300 CPU-seconds of the agent.
# Thread pools default to the task's 2 CPUs (v3): PyTorch/BLAS otherwise start one thread per host core and spend the
# CPU budget in seconds of wall time while crowding the shared worker (pilot1: "wall 48s but CPU 294s"). The agent can
# still set its own values.
case "$(cat /proc/$PPID/comm 2>/dev/null)" in
  node|ld-linux-x86-64*|pi)
    ulimit -St 300 2>/dev/null; ulimit -Ht 305 2>/dev/null
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" \
           OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}" ;;
esac

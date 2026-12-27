# Formal verification and logic synthesis for the chip-design candidates (CANDIDATES.md tiers a and
# b). Icarus Verilog, Yosys, Verilator and the SMT solvers come from the apt declaration; this
# fragment adds the SBY front end (ISC), which no Debian release packages, at a pinned commit.
#
# No netlist corpus ships in the image: each grader places its own pinned design. Only SBY is added,
# a few hundred kilobytes of Python, so the image stays far inside the disk of one Daytona sandbox
# (PER_SANDBOX_MAXIMUM in lib/shellbox/src/shellbox/backends/daytona/usage_cli.py).
ARG SBY_COMMIT=b21f778333efc1e7c33fe22b56d43f87e4f759d4
ENV PATH=/opt/sby:$PATH
RUN git init -q /opt/sby \
    && cd /opt/sby \
    && git fetch -q --depth 1 https://github.com/YosysHQ/sby.git "${SBY_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git \
    && chmod -R a+rX /opt/sby
# One proof keeps a Yosys install without yosys-smtbmc, a missing solver, or a broken SBY checkout
# out of the image instead of out of a grading run. The property is a tautology, so a solver that
# fails to prove it is broken, not unlucky.
RUN mkdir -p /tmp/sby-smoke \
    && cd /tmp/sby-smoke \
    && printf 'module smoke(input clk, input a);\n`ifdef FORMAL\nalways @(posedge clk) assert(a == a);\n`endif\nendmodule\n' \
      > smoke.sv \
    && printf '[options]\nmode prove\ndepth 1\n[engines]\nsmtbmc\n[script]\nread -formal smoke.sv\nprep\n' \
      > smoke.sby \
    && sby -f smoke.sby \
    && rm -rf /tmp/sby-smoke

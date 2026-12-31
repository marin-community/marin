# Formal verification and logic synthesis for chip-design RL tasks. Icarus Verilog, Yosys,
# Verilator and the SMT solvers come from the apt declaration; this fragment installs the SBY front
# end (ISC), which no Debian release packages, at a pinned commit. SBY's repository has no launcher
# at its root, so it is installed with its own Makefile under /opt/sby (bin/sby and share/yosys).
#
# No netlist corpus ships in the image: each grader places its own pinned design. Only SBY is added,
# a few hundred kilobytes of Python, so the image stays far inside the disk of one Daytona sandbox
# (PER_SANDBOX_MAXIMUM in lib/shellbox/src/shellbox/backends/daytona/usage_cli.py).
ARG SBY_COMMIT=b21f778333efc1e7c33fe22b56d43f87e4f759d4
ENV PATH=/opt/sby/bin:$PATH
RUN git init -q /opt/sby/src \
    && cd /opt/sby/src \
    && git fetch -q --depth 1 https://github.com/YosysHQ/sby.git "${SBY_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && rm -rf .git \
    && make install PREFIX=/opt/sby \
    && cd / \
    && rm -rf /opt/sby/src \
    && chmod -R a+rX /opt/sby
# One proof keeps a Yosys install without yosys-smtbmc, a missing solver, or a broken SBY checkout
# out of the image instead of out of a grading run. The property is a tautology, so a solver that
# fails to prove it is broken, not unlucky. SBY imports click, which the lock sync installs at the
# pinned version after this fragment; the smoke proof only needs a click, so it installs one here.
RUN uv pip install --system --no-cache click \
    && mkdir -p /tmp/sby-smoke \
    && cd /tmp/sby-smoke \
    && printf 'module smoke(input clk, input a);\n`ifdef FORMAL\nalways @(posedge clk) assert(a == a);\n`endif\nendmodule\n' \
      > smoke.sv \
    && printf '[options]\nmode prove\ndepth 1\n[engines]\nsmtbmc z3\n[files]\nsmoke.sv\n[script]\nread -formal /tmp/sby-smoke/smoke.sv\nprep -top smoke\n' \
      > smoke.sby \
    && sby -f smoke.sby \
    && rm -rf /tmp/sby-smoke

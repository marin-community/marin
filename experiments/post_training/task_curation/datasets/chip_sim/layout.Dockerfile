# Physical design and analog sizing for chip-design RL tasks (PPA / analog).
# The netlist tools, ngspice and the layout tools come from the apt declaration; this fragment adds
# the OpenROAD flow scripts and the sky130 process kit, both at pinned commits, so a placed netlist
# can be checked for equivalence and an analog netlist simulated against one kit version.
#
# The kit is built for sky130 only: the ORFS designs this environment grades are sky130hd, every
# extra kit multiplies the layer size, and a build that also enables gf180mcu installs 8.1 GiB of
# kits on its own. Sources, object files and the OpenROAD build trees are
# removed in the layers that create them, which keeps the image inside the disk of one Daytona
# sandbox (PER_SANDBOX_MAXIMUM in lib/shellbox/src/shellbox/backends/daytona/usage_cli.py); the
# first build of this declaration must confirm the size and record it.
ARG ORFS_COMMIT=20253ba8421cf2d9e57001da128d8b7e37b40468
ARG OPEN_PDKS_COMMIT=196b1cb35212a08ab2c52bf293dd96154a9e8b7d
ARG MAGIC_COMMIT=c0c9c8f4e1b47137ecb867df328c3bf1b181902c
# PDK_ROOT and PDK come from the declaration, which emits them before this fragment runs.
#
# open_pdks refuses to generate the sky130 cell views without Magic, and Debian trixie has no Magic
# package, so Magic is built from source at a pinned commit before the kit.
RUN git init -q /tmp/magic \
    && cd /tmp/magic \
    && git fetch -q --depth 1 https://github.com/RTimothyEdwards/magic.git "${MAGIC_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && ./configure --prefix=/usr/local \
    && make -j"$(nproc)" \
    && make install \
    && cd / \
    && rm -rf /tmp/magic \
    && magic --version
# The OpenROAD and ibex sources are initialized below and built into tools/install; the source
# checkouts are removed with the build trees, because the flow runs the installed binaries and the
# image has to stay inside one Daytona sandbox's disk. ORFS' installer puts bazelisk and the flow's
# Python packages (including the KLayout module that writes the GDS) in the virtual environment
# VIRTUAL_ENV names. The clone records origin, because ORFS' submodule URLs are relative to it, and
# only the OpenROAD and sky130hd ibex sources are initialized: the other design submodules are
# licenses and gigabytes this family never grades.
ENV VIRTUAL_ENV=/opt/orfs/.venv
ENV PATH=/opt/orfs/flow:/opt/orfs/tools/install/OpenROAD/bin:/opt/orfs/.venv/bin:$PATH
RUN git init -q /opt/orfs \
    && cd /opt/orfs \
    && git remote add origin https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git \
    && git fetch -q --depth 1 origin "${ORFS_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && git submodule update -q --init --recursive --depth 1 -- tools/OpenROAD flow/designs/src/ibex_sv \
    && ./etc/DependencyInstaller.sh -common \
    && ./build_openroad.sh --local --no_init \
    && rm -rf /opt/orfs/.git /opt/orfs/tools/build /opt/orfs/tools/src /opt/orfs/tools/OpenROAD \
    && chmod -R a+rX /opt/orfs
RUN git init -q /tmp/open-pdks \
    && cd /tmp/open-pdks \
    && git fetch -q --depth 1 https://github.com/RTimothyEdwards/open_pdks.git "${OPEN_PDKS_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && ./configure --prefix="${PDK_ROOT}" --enable-sky130-pdk --disable-gf180mcu-pdk \
    && make -j"$(nproc)" \
    && make install \
    && cd / \
    && rm -rf /tmp/open-pdks \
    && chmod -R a+rX "${PDK_ROOT}"
# The flow is only useful with the OpenROAD binary, the flow Makefile, the standard-cell Liberty the
# timing stages read, the ngspice corners and library the analog testbenches include, the KLayout
# technology file, and the ibex sources the layout tasks place; check each one so a partial flow or
# kit fails here instead of in a grading run.
RUN test -x /opt/orfs/tools/install/OpenROAD/bin/openroad \
    && /opt/orfs/tools/install/OpenROAD/bin/openroad -version \
    && test -f /opt/orfs/flow/Makefile \
    && test -f /opt/orfs/flow/designs/src/ibex_sv/ibex_core.sv \
    && "${VIRTUAL_ENV}/bin/python3" -c 'import klayout' \
    && test -f "${PDK_ROOT}/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib" \
    && test -f "${PDK_ROOT}/sky130A/libs.tech/ngspice/corners/tt.spice" \
    && test -f "${PDK_ROOT}/sky130A/libs.tech/ngspice/sky130.lib.spice" \
    && test -f "${PDK_ROOT}/sky130A/libs.tech/klayout/sky130A.lyt"
# A resistor divider whose operating point is 0.5 V keeps an ngspice without a working operating-point
# analysis out of the analog graders.
RUN mkdir -p /tmp/ngspice-smoke \
    && cd /tmp/ngspice-smoke \
    && printf 'voltage divider\nV1 in 0 1\nR1 in mid 1k\nR2 mid 0 1k\n.control\nop\nprint v(mid)\n.endc\n.end\n' \
      > divider.sp \
    && ngspice -b divider.sp > divider.log \
    && grep -Eq 'v\(mid\) *= *5(\.0+)?e-01' divider.log \
    && cd / \
    && rm -rf /tmp/ngspice-smoke

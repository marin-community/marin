# Physical design and analog sizing for chip-design RL tasks (PPA / analog).
# The netlist tools, ngspice and the layout tools come from the apt declaration; this fragment adds
# Magic (needed by open_pdks to generate sky130 views), the OpenROAD flow scripts and a slim
# sky130A process kit, all at pinned commits, so a placed netlist can be checked for equivalence
# and an analog netlist simulated against one kit version.
#
# Only sky130A with the primitive, high-density standard-cell and KLayout libraries is built: the
# full open_pdks default (sky130A + sky130B + gf180mcu + all cell/SRAM libraries) installs 8.1 GiB,
# whereas this slim sky130A build measures 439 MiB on Debian trixie. Sources, object files, Bazel
# caches and the OpenROAD build trees are removed in the layers that create them so the image stays
# inside the disk of one Daytona sandbox
# (PER_SANDBOX_MAXIMUM in lib/shellbox/src/shellbox/backends/daytona/usage_cli.py).
ARG ORFS_COMMIT=20253ba8421cf2d9e57001da128d8b7e37b40468
ARG OPEN_PDKS_COMMIT=196b1cb35212a08ab2c52bf293dd96154a9e8b7d
ARG MAGIC_COMMIT=c0c9c8f4e1b47137ecb867df328c3bf1b181902c
ARG BAZEL_VERSION=9.3.2
# PDK_ROOT and PDK come from the declaration, which emits them before this fragment runs.
#
# open_pdks unconditionally requires Magic to generate the sky130 cell views (even with
# --disable-magic), and Debian trixie has no Magic package, so Magic is built from source at a
# pinned commit before the kit.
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
# checkouts and Bazel cache are removed with the build trees because the flow runs the installed
# binaries and the image has to stay inside one Daytona sandbox's disk. ORFS's Ubuntu-only
# DependencyInstaller.sh rejects Debian trixie, so this step installs the pinned Bazel binary
# OpenROAD's .bazelversion requires and creates VIRTUAL_ENV with the KLayout Python package the
# flow's GDS/DRC/LVS scripts import. The clone records origin because ORFS's submodule URLs are
# relative to it, and initializes only OpenROAD and ibex_sv.
ENV VIRTUAL_ENV=/opt/orfs/.venv
ENV PATH=/opt/orfs/flow:/opt/orfs/tools/install/OpenROAD/bin:/opt/orfs/tools/install/yosys/bin:/opt/orfs/.venv/bin:$PATH
RUN git init -q /opt/orfs \
    && cd /opt/orfs \
    && git remote add origin https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git \
    && git fetch -q --depth 1 origin "${ORFS_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && git submodule update -q --init --recursive --depth 1 -- tools/OpenROAD flow/designs/src/ibex_sv \
    && ARCH="$(dpkg --print-architecture)" \
    && BAZEL_ARCH="$( [ "${ARCH}" = "amd64" ] && echo x86_64 || echo "${ARCH}" )" \
    && curl -fsSL -o /usr/local/bin/bazel \
      "https://github.com/bazelbuild/bazel/releases/download/${BAZEL_VERSION}/bazel-${BAZEL_VERSION}-linux-${BAZEL_ARCH}" \
    && chmod +x /usr/local/bin/bazel \
    && ln -sf /usr/local/bin/bazel /usr/local/bin/bazelisk \
    && uv venv --python 3.12 "${VIRTUAL_ENV}" \
    && uv pip install --python "${VIRTUAL_ENV}/bin/python" --no-cache klayout==0.30.14 pyyaml==6.0.2 \
    && ./build_openroad.sh --local --no_init --openroad-args '-no-gui' \
    && rm -rf /opt/orfs/.git /opt/orfs/tools/build /opt/orfs/tools/src /opt/orfs/tools/OpenROAD \
      /opt/orfs/build /opt/orfs/build_openroad.log /root/.cache /usr/local/bin/bazel /usr/local/bin/bazelisk \
    && chmod -R a+rX /opt/orfs
# Build only sky130A with the primitive (ngspice), sky130_fd_sc_hd and KLayout libraries; open_pdks
# installs under ${PDK_ROOT}/share/pdk/sky130A, so symlink ${PDK_ROOT}/sky130A for callers expecting
# the top-level PDK_ROOT/sky130A layout.
RUN git init -q /tmp/open-pdks \
    && cd /tmp/open-pdks \
    && git fetch -q --depth 1 https://github.com/RTimothyEdwards/open_pdks.git "${OPEN_PDKS_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && ./configure --prefix="${PDK_ROOT}" \
      --enable-sky130-pdk \
      --with-sky130-variants=A \
      --disable-gf180mcu-pdk \
      --enable-primitive-sky130 \
      --enable-sc-hd-sky130 \
      --enable-klayout-sky130 \
      --disable-io-sky130 \
      --disable-sc-hs-sky130 \
      --disable-sc-ms-sky130 \
      --disable-sc-ls-sky130 \
      --disable-sc-lp-sky130 \
      --disable-sc-hdll-sky130 \
      --disable-sc-hvl-sky130 \
      --disable-sram-sky130 \
      --disable-sram-space-sky130 \
      --disable-reram-sky130 \
      --disable-alpha-sky130 \
      --disable-xschem-sky130 \
      --disable-precheck-sky130 \
      --disable-osu-t12-sky130 \
      --disable-osu-t15-sky130 \
      --disable-osu-t18-sky130 \
      --disable-irsim \
      --disable-qflow \
      --disable-xcircuit \
      --disable-xschem \
      --disable-librelane \
    && make -j"$(nproc)" \
    && make install \
    && cd / \
    && rm -rf /tmp/open-pdks \
    && ln -sfn "${PDK_ROOT}/share/pdk/sky130A" "${PDK_ROOT}/sky130A" \
    && chmod -R a+rX "${PDK_ROOT}"
# The flow is only useful with the OpenROAD and Yosys binaries, the flow Makefile, the standard-cell
# Liberty the timing stages read, the ngspice corners and library the analog testbenches include,
# the KLayout technology file, and the ibex sources the layout tasks place; check each one so a
# partial flow or kit fails here instead of in a grading run.
RUN test -x /opt/orfs/tools/install/OpenROAD/bin/openroad \
    && /opt/orfs/tools/install/OpenROAD/bin/openroad -version \
    && test -x /opt/orfs/tools/install/yosys/bin/yosys \
    && /opt/orfs/tools/install/yosys/bin/yosys -V \
    && test -f /opt/orfs/flow/Makefile \
    && test -f /opt/orfs/flow/designs/src/ibex_sv/ibex_core.sv \
    && "${VIRTUAL_ENV}/bin/python3" -c 'import klayout, yaml' \
    && test -f "${PDK_ROOT}/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib" \
    && test -f "${PDK_ROOT}/sky130A/libs.tech/ngspice/corners/tt.spice" \
    && test -f "${PDK_ROOT}/sky130A/libs.tech/ngspice/sky130.lib.spice" \
    && test -f "${PDK_ROOT}/sky130A/libs.tech/klayout/tech/sky130A.lyt"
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

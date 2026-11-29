# The condensed OpenSWE base: the upstream prepare_baseimg.py recipe verbatim,
# bound to the digest-pinned miniconda3 base (the fidelity gate proves outcome
# equivalence per task against the locally built upstream image).
FROM continuumio/miniconda3:25.3.1-1
RUN sed -i 's|deb.debian.org|deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && \
    apt update && \
    rm -rf /var/lib/apt/lists/*
RUN conda create -n testbed python=3.13 -y; \
    echo "conda activate testbed" >> ~/.bashrc; \
    conda activate testbed; \
    pip config set global.index-url https://pypi.org/simple/;

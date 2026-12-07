# The task-local PythonKernel needs IPython; math tool calls use the pinned
# numerical libraries. Verifyit's math grader runs on the rollout host.
ARG BASE=python:3.10.22-slim-bookworm@sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370
FROM ${BASE} AS dependencies
COPY requirements.txt /tmp/requirements.txt
# SciPy imports NumPy's missing-value sentinel from _core/tests at runtime.
RUN python -m pip install --no-cache-dir --only-binary=:all: --require-hashes \
      --prefix=/install -r /tmp/requirements.txt \
    && cp /install/lib/python3.10/site-packages/numpy/_core/tests/_natype.py /tmp/numpy_natype.py \
    && find /install -type d \( -name tests -o -name test -o -name __pycache__ \) \
      -prune -exec rm -rf '{}' + \
    && mkdir -p /install/lib/python3.10/site-packages/numpy/_core/tests \
    && cp /tmp/numpy_natype.py /install/lib/python3.10/site-packages/numpy/_core/tests/_natype.py \
    && touch /install/lib/python3.10/site-packages/numpy/_core/tests/__init__.py \
    && rm -rf /install/share/doc /install/share/man

FROM ${BASE}
COPY --from=dependencies /install/ /usr/local/
RUN rm -rf /usr/share/doc /usr/share/man /usr/local/share/doc /usr/local/share/man \
      /root/.cache /usr/local/lib/python3.10/test \
    && mkdir -p /workspace && chmod 1777 /workspace \
    && python -c 'from IPython.core.interactiveshell import InteractiveShell; import scipy.integrate as s; assert abs(s.quad(lambda x: x*x, 0, 1)[0] - 1/3) < 1e-12'
WORKDIR /workspace

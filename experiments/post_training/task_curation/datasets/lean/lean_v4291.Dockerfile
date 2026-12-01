# Lean v4.29.1, Mathlib v4.29.1 and Prime Intellect's proof checker for the Lean proof grader
# (lean_grade.py beside this file), pinned to the toolchain RenaissanceLabsEU/math declares:
# its lean/lean-toolchain names leanprover/lean4:v4.29.1 and its lakefile requires Mathlib
# v4.29.1 (lake-manifest rev 5e932f97dd25535344f80f9dd8da3aab83df0fe6). A task's spec
# environment is part of the data: tasks run in the toolchain they were written for, and
# grading at a newer Lean would score version drift as task failure. The fragment is
# lean.Dockerfile's with the pins moved; lean_grade.LEAN_VERSION must name 4.29.1 for tasks
# graded here (the build checks Mathlib's own lean-toolchain is LEAN_TOOLCHAIN).
#
# Every download is pinned: elan by the SHA-256 of its release archive, Mathlib by commit (one whose
# lean-toolchain is LEAN_TOOLCHAIN, which the build checks) with the prebuilt object files that
# `lake exe cache get` fetches, and the checker by commit: `lean-export` and `lean-verify` from
# PrimeIntellect-ai/prime-envs (packages/lean_common/image/checker, Apache-2.0; its LICENSE is copied
# beside the build). The build makes three changes to the checker: `sameExpr` no longer skips expressions
# that are already equal, so each one is compared through its own module's matchers, which
# `unchangedDeps` relies on; and the two Lean v4.34.1 APIs it uses — `addDeclCore`'s separate
# recursion-depth argument and `Kernel.Environment.replay` — are backported to the v4.29.1 API
# (see the checker step below). Grading runs `lean` directly with the LEAN_PATH recorded here, so
# it needs neither the network nor Lake.
ARG ELAN_VERSION=4.2.4
ARG ELAN_SHA256=42b94d4244e8353142c456ec0e4ca6528fd898a6c604d4059f494e706e431f63
ARG MATHLIB_COMMIT=5e932f97dd25535344f80f9dd8da3aab83df0fe6
ARG LEAN_TOOLCHAIN=leanprover/lean4:v4.29.1
ARG PRIME_ENVS_COMMIT=15e4e9d2f7d52d8d725a2668e483cf51a067e5ba
ENV ELAN_HOME=/opt/elan
ENV PATH=/opt/elan/bin:$PATH
RUN curl -fsSL "https://github.com/leanprover/elan/releases/download/v${ELAN_VERSION}/elan-x86_64-unknown-linux-gnu.tar.gz" \
      -o /tmp/elan.tar.gz \
    && echo "${ELAN_SHA256}  /tmp/elan.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/elan.tar.gz -C /tmp elan-init \
    && /tmp/elan-init -y --default-toolchain none --no-modify-path \
    && rm /tmp/elan.tar.gz /tmp/elan-init
# The Mathlib cache unpacks object files readable by root only; they are opened up in the same layer,
# since a later chmod would store a second copy of Mathlib. The v4.29.1-era `cache` CLI resolves the
# repository from the `origin` git remote ("No such remote 'origin'" without one, unlike the newer
# cache in the v4.34.1 lean.Dockerfile), so the fetch pattern must set it.
RUN git init -q /opt/lean/mathlib \
    && cd /opt/lean/mathlib \
    && git remote add origin https://github.com/leanprover-community/mathlib4.git \
    && git fetch -q --depth 1 origin "${MATHLIB_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && test "$(cat lean-toolchain)" = "${LEAN_TOOLCHAIN}" \
    && elan default "${LEAN_TOOLCHAIN}" \
    && lake exe cache get \
    && lake build Mathlib \
    && lake env printenv LEAN_PATH > /opt/lean/lean-path \
    && readlink -f "$(elan which lean)" > /opt/lean/lean-bin \
    && rm -rf .git \
    && chmod -R a+rX /opt/elan /opt/lean
# The checker, backported to the v4.29.1 API in the same step that applies the sameExpr change.
# Lean v4.34.1 split addDeclCore's heartbeat budget into maxHeartbeats : Nat + maxRecDepth : USize
# and added Kernel.Environment.replay; v4.29.1 has addDeclCore (env) (maxHeartbeats : USize)
# (decl) (cancelTk?) and no kernel replay, so the replay becomes a dependency-ordered fold of the
# kernel's own addDeclCore over the submission's constants — what Lean core's replayConsts itself
# does internally at this version. The replay-fold lines are written with printf and spliced with
# sed's POSIX r command (a newline in a sed replacement is not portable); every pattern is
# anchored to whole lines so any upstream drift fails the build instead of silently skipping
# the backport.
RUN git init -q /tmp/prime-envs \
    && cd /tmp/prime-envs \
    && git fetch -q --depth 1 https://github.com/PrimeIntellect-ai/prime-envs.git "${PRIME_ENVS_COMMIT}" \
    && git checkout -q FETCH_HEAD \
    && cp -r packages/lean_common/image/checker /opt/lean/verify \
    && cp LICENSE /opt/lean/verify/LICENSE \
    && cd /opt/lean/verify \
    && rm -rf /tmp/prime-envs \
    && sed -i 's/^    match env.addDeclCore 0 defaultMaxRecDepth.toUSize decl none with$/    match env.addDeclCore 0 decl none with/' Main.lean \
    && test "$(grep -c 'match env.addDeclCore 0 decl none with' Main.lean)" = 1 \
    && sed -i 's/^  let kenv ← try Kernel.Environment.replay toReplay env.toKernelEnv catch e =>$/  let mut kenv := env.toKernelEnv/' Main.lean \
    && test "$(grep -c 'let mut kenv := env.toKernelEnv' Main.lean)" = 1 \
    && printf '%s\n' \
      '  for n in dependencyOrder toReplay toReplay.keysArray do' \
      '    let some ci := toReplay[n]? | continue' \
      '    let decl ← match ci with' \
      '      | .thmInfo thm => pure (.thmDecl thm)' \
      '      | .defnInfo defn => pure (.defnDecl defn)' \
      '      | .axiomInfo ax => pure (.axiomDecl ax)' \
      '      | _ => return ← failAll targets s!"declaration {n} in the proof is not a definition or theorem"' \
      '    match kenv.addDeclCore 0 decl none with' \
      '    | .ok e => kenv := e' \
      '    | .error e => return ← failAll targets s!"kernel rejected the proof: {← (e.toMessageData {}).toString}"' \
      > /tmp/replay-fold.lean \
    && sed -i 's/^    return ← failAll targets s!"kernel rejected the proof: {e}"$/REPLAY_FOLD/' Main.lean \
    && sed -i '/^REPLAY_FOLD$/r /tmp/replay-fold.lean' Main.lean \
    && sed -i '/^REPLAY_FOLD$/d' Main.lean \
    && rm /tmp/replay-fold.lean \
    && test "$(grep -c 'kenv.addDeclCore 0 decl none' Main.lean)" = 1 \
    && ! grep -q 'Kernel.Environment.replay' Main.lean \
    && sed -i 's/^  a == b || proofFree ma (unfoldMatchers ma a) == proofFree mb (unfoldMatchers mb b)$/  proofFree ma (unfoldMatchers ma a) == proofFree mb (unfoldMatchers mb b)/' Main.lean \
    && test "$(grep -c '^  proofFree ma (unfoldMatchers ma a) == proofFree mb (unfoldMatchers mb b)$' Main.lean)" = 1 \
    && ! grep -q 'a == b || proofFree' Main.lean \
    && echo "${LEAN_TOOLCHAIN}" > lean-toolchain \
    && lake build \
    && chmod -R a+rX /opt/lean/verify
# An unprivileged user compiles a Mathlib file offline, as the grader's candidate step does.
RUN printf 'import Mathlib\ntheorem check (n : Nat) : n + 0 = n := by simp\n' > /tmp/check.lean \
    && chmod 644 /tmp/check.lean \
    && cd /tmp \
    && setpriv --reuid=65534 --regid=65534 --clear-groups \
      env LEAN_PATH="$(cat /opt/lean/lean-path)" "$(cat /opt/lean/lean-bin)" /tmp/check.lean \
    && rm /tmp/check.lean

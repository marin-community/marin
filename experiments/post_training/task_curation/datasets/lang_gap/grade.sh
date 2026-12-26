#!/bin/sh
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Grade one code-completion reply by running the pinned test harness.
#
# The runtime writes the model's reply to $ANSWER. This script reads the two
# per-task text files the converter ships — /tests/pre.txt before the reply and
# /tests/post.txt after it — assembles the program the source's harness expects,
# builds it with the toolchain /tests/lang.txt names, and prints the reward (1
# or 0) as its last stdout line. A missing toolchain is an infrastructure
# failure, so it exits nonzero instead of scoring the reply zero.

set -u

answer_path="${ANSWER:?the grader must set ANSWER to the reply path}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export HOME="$work"
lang="$(cat /tests/lang.txt)"
mkdir -p "$work/src"

require_tool() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "missing toolchain: $1" >&2
        exit 1
    }
}

# The reply is its last fenced block when it has one, otherwise the whole reply.
awk '
BEGIN { fenced = 0; block = ""; last = "" }
/^[[:space:]]*```/ {
    if (fenced) { last = block }
    block = ""
    fenced = !fenced
    next
}
fenced { block = block $0 "\n" }
END { if (fenced) { last = block }; printf "%s", last }
' "$answer_path" >"$work/reply"
if [ ! -s "$work/reply" ]; then
    cat "$answer_path" >"$work/reply"
fi

# /tests/pre.txt ends at the point the model was asked to continue from, and
# /tests/post.txt holds the shipped tests. Each part is newline-separated so a
# source whose text does not end with one still assembles.
assemble() {
    target="$1"
    cat /tests/pre.txt >"$target"
    if [ -s "$target" ]; then printf '\n' >>"$target"; fi
    cat "$work/reply" >>"$target"
    printf '\n' >>"$target"
    if [ -s /tests/post.txt ]; then
        cat /tests/post.txt >>"$target"
        printf '\n' >>"$target"
    fi
}

# A minimal stand-in for the assertion package McEval's Go tests import. The
# upstream harness ships no license to vendor, and these tests use only
# New/Equal/InDelta/True/False, whose behaviour is the package-level
# reflect.DeepEqual and numeric-delta checks reimplemented here.
write_go_module() {
    mkdir -p "$work/go/testify/assert"
    cat >"$work/go/testify/go.mod" <<'EOF'
module github.com/stretchr/testify

go 1.21
EOF
    cat >"$work/go/testify/assert/assert.go" <<'EOF'
package assert

import (
	"math"
	"reflect"
)

type TestingT interface {
	Errorf(format string, args ...interface{})
}

type Assertions struct{ t TestingT }

func New(t TestingT) *Assertions { return &Assertions{t: t} }

func equal(expected, actual interface{}) bool {
	if expected == nil || actual == nil {
		return expected == actual
	}
	if want, ok := expected.([]byte); ok {
		got, ok := actual.([]byte)
		return ok && string(want) == string(got)
	}
	return reflect.DeepEqual(expected, actual)
}

func toFloat(value interface{}) (float64, bool) {
	switch v := value.(type) {
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int8:
		return float64(v), true
	case int16:
		return float64(v), true
	case int32:
		return float64(v), true
	case int64:
		return float64(v), true
	case uint:
		return float64(v), true
	case uint8:
		return float64(v), true
	case uint16:
		return float64(v), true
	case uint32:
		return float64(v), true
	case uint64:
		return float64(v), true
	}
	return 0, false
}

func withinDelta(expected, actual interface{}, delta float64) bool {
	want, wantOK := toFloat(expected)
	got, gotOK := toFloat(actual)
	if !wantOK || !gotOK || math.IsNaN(want) || math.IsNaN(got) {
		return false
	}
	return math.Abs(want-got) <= delta
}

func Equal(t TestingT, expected, actual interface{}, msgAndArgs ...interface{}) bool {
	if !equal(expected, actual) {
		t.Errorf("Not equal: expected %#v, actual %#v %v", expected, actual, msgAndArgs)
		return false
	}
	return true
}

func InDelta(t TestingT, expected, actual interface{}, delta float64, msgAndArgs ...interface{}) bool {
	if !withinDelta(expected, actual, delta) {
		t.Errorf("Not within %v of %#v: %#v %v", delta, expected, actual, msgAndArgs)
		return false
	}
	return true
}

func True(t TestingT, value bool, msgAndArgs ...interface{}) bool {
	if !value {
		t.Errorf("Expected true %v", msgAndArgs)
		return false
	}
	return true
}

func False(t TestingT, value bool, msgAndArgs ...interface{}) bool {
	if value {
		t.Errorf("Expected false %v", msgAndArgs)
		return false
	}
	return true
}

func (a *Assertions) Equal(expected, actual interface{}, msgAndArgs ...interface{}) bool {
	return Equal(a.t, expected, actual, msgAndArgs...)
}

func (a *Assertions) InDelta(expected, actual interface{}, delta float64, msgAndArgs ...interface{}) bool {
	return InDelta(a.t, expected, actual, delta, msgAndArgs...)
}

func (a *Assertions) True(value bool, msgAndArgs ...interface{}) bool {
	return True(a.t, value, msgAndArgs...)
}

func (a *Assertions) False(value bool, msgAndArgs ...interface{}) bool {
	return False(a.t, value, msgAndArgs...)
}
EOF
    cat >"$work/go/go.mod" <<'EOF'
module mceval

go 1.21

require github.com/stretchr/testify v1.0.0

replace github.com/stretchr/testify => ./testify
EOF
}

run_grader() {
    case "$lang" in
    perl)
        require_tool perl
        assemble "$work/src/prog.pl"
        perl "$work/src/prog.pl"
        ;;
    r)
        require_tool Rscript
        assemble "$work/src/prog.R"
        Rscript "$work/src/prog.R"
        ;;
    julia)
        require_tool julia
        assemble "$work/src/prog.jl"
        julia "$work/src/prog.jl"
        ;;
    go)
        require_tool go
        write_go_module
        assemble "$work/go/prog_test.go"
        # MultiPL-E names its Go package after the problem, so the assembled file is the package's only
        # source; go test needs one non-test file in the package to build it.
        awk '/^package / { print "package " $2; exit }' "$work/go/prog_test.go" >"$work/go/doc.go"
        (
            cd "$work/go" || exit 1
            GOFLAGS=-mod=mod GOPROXY=off GOCACHE="$work/gocache" GOTOOLCHAIN=local go test .
        )
        ;;
    rust)
        require_tool rustc
        assemble "$work/src/prog.rs"
        rustc --edition 2021 "$work/src/prog.rs" -o "$work/src/prog" && "$work/src/prog"
        ;;
    rust-test)
        require_tool rustc
        assemble "$work/src/prog.rs"
        rustc --edition 2021 --test "$work/src/prog.rs" -o "$work/src/prog" && "$work/src/prog"
        ;;
    swift)
        require_tool swiftc
        assemble "$work/src/prog.swift"
        swiftc "$work/src/prog.swift" -o "$work/src/prog" && "$work/src/prog"
        ;;
    fortran)
        require_tool gfortran
        assemble "$work/src/prog.f90"
        gfortran -std=f2008 "$work/src/prog.f90" -o "$work/src/prog" && "$work/src/prog"
        ;;
    vb)
        require_tool dotnet
        mkdir -p "$work/vb"
        # The image's SDK targets its own .NET major; asking for a fixed one would need a targeting pack
        # the sandbox cannot download.
        framework="net$(dotnet --list-sdks | awk 'NR == 1 { split($1, v, "."); print v[1] }').0"
        cat >"$work/vb/prog.vbproj" <<EOF
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>$framework</TargetFramework>
    <RootNamespace>Prog</RootNamespace>
    <Optimize>false</Optimize>
    <DebugType>full</DebugType>
  </PropertyGroup>
</Project>
EOF
        assemble "$work/vb/Program.vb"
        build_log="$work/vb/build.log"
        if ! DOTNET_CLI_HOME="$work/dotnet" DOTNET_NOLOGO=1 DOTNET_CLI_TELEMETRY_OPTOUT=1 \
            DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1 \
            dotnet build "$work/vb/prog.vbproj" -c Debug --nologo -v q >"$build_log" 2>&1; then
            cat "$build_log" >&2
            return 1
        fi
        dotnet "$work/vb/bin/Debug/$framework/prog.dll"
        ;;
    *)
        echo "unknown grade language: $lang" >&2
        exit 1
        ;;
    esac
}

if run_grader >"$work/stdout.log" 2>"$work/stderr.log"; then
    cat "$work/stdout.log" >&2
    cat "$work/stderr.log" >&2
    printf '1\n'
else
    cat "$work/stdout.log" >&2
    cat "$work/stderr.log" >&2
    printf '0\n'
fi

#!/usr/bin/env bash
# Builds a markdown test report from the output of the unit tests binary,
# run with `--test-threads 1 --nocapture`.
# usage: test-report.sh <test output file> <title>
# Prints the report on stdout; exits with 1 if a test failed.
set -euo pipefail

out="$1"
title="$2"

echo "### $title"
echo
echo "| Test | Result |"
echo "|---|---|"
awk '
    function flush() {
        if (cur == "") return
        if (st == "FAILED") { res = "❌ failed"; failed = 1 }
        else if (skip != "") res = "⏭️ skipped (" skip ")"
        else if (st == "ok") res = "✅ passed"
        else { res = "❓ unknown"; failed = 1 }
        printf "| `%s` | %s |\n", cur, res
        cur = ""
    }
    /^test [^ ]+ (- should panic )?\.\.\. / {
        flush()
        cur = $2; sub(/^lib_test::/, "", cur); st = ""; skip = ""
    }
    cur != "" {
        if (match($0, /[a-z0-9\/]+ not available -- skipped/))
            skip = substr($0, RSTART, RLENGTH - length(" not available -- skipped"))
        if ($0 ~ /(^| )ok$/) st = "ok"
        if ($0 ~ /(^| )FAILED$/) st = "FAILED"
    }
    /^test result:/ { flush(); summary = $0 }
    END {
        flush()
        print ""
        if (summary != "") printf "`%s`\n", summary
        else { print "**no test result found**"; failed = 1 }
        exit failed
    }
' "$out"

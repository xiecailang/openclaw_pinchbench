#!/bin/bash
# Kill openclaw processes (called from benchmark script to avoid self-match)
ps aux | awk '/[o]penclaw/ {print $2}' | xargs -r kill -9 2>/dev/null
exit 0

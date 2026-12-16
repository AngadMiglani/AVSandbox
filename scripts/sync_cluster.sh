#!/bin/bash
# Send the current commit to the cluster checkout over the shared ssh connection (no GitHub push needed).
set -euo pipefail
export GIT_SSH_COMMAND="ssh -o ControlPath=$HOME/.ssh/cm-duke -o BatchMode=yes"
H=asm159@login.cs.duke.edu
git push -q -f "$H:AVSandbox" HEAD:refs/heads/from-laptop
ssh -o ControlPath="$HOME/.ssh/cm-duke" -o BatchMode=yes "$H" 'cd ~/AVSandbox && git merge -q --ff-only from-laptop && git log --oneline -1'

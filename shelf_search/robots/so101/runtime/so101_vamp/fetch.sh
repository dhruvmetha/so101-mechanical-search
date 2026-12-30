#!/bin/bash
# Download only the header sources required by build.sh at the tested commits.
set -euo pipefail
directory=${1:?path to dependency directory}
mkdir -p "$directory"
cd "$directory"
fetch_pinned_repo() {
    local project=$1 revision=$2 checkout=${1##*/}
    if [[ ! -e "$checkout" ]]; then
        git init -q "$checkout"
        git -C "$checkout" fetch --depth 1 "https://github.com/$project.git" "$revision"
        git -C "$checkout" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$checkout" rev-parse HEAD)" == "$revision" ]] || exit 1
    git -C "$checkout" diff --exit-code HEAD
}
fetch_pinned_repo KavrakiLab/vamp 7a5052da0565ac17825af217ea82978ad46b28f6
fetch_pinned_repo kavrakilab/nigh 97130999440647c204e0265d05a997dbd8da4e70
fetch_pinned_repo orlp/pdqsort b1ef26a55cdb60d236a5cb199c4234c704f46726

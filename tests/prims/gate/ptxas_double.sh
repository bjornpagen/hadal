#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Test double. The fixture controls the diagnostic stream, exit status and presence of ELF magic.
set -eu
test "$#" = 7
test "$1" = -arch=sm_86
test "$2" = -v
test "$3" = --warn-on-spills
test "$4" = --Werror
test "$5" = -o
cat "$7.report" >&2
case "$7" in
	*/failed.ptx) exit 9 ;;
	*/missing_image.ptx) exit 0 ;;
esac
printf '\177ELF' > "$6"

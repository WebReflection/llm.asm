#!/bin/sh
# check_tree.sh -- fail if the tree tracks a built executable or a file over
# 2 MiB. Run by CI and before a push.
rc=0
for f in $(git ls-files); do
	[ -f "$f" ] || continue
	size=$(wc -c < "$f")
	if [ "$size" -gt 2097152 ]; then echo "too large ($size bytes): $f"; rc=1; fi
	case "$(head -c 4 "$f" | od -An -tx1 | tr -d ' \n')" in
	7f454c46|cffaedfe|cafebabe|4d5a*) echo "executable: $f"; rc=1;;
	esac
done
exit $rc

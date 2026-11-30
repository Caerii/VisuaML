from pathlib import Path
import subprocess
import json
from collections import Counter

def git(*args):
    return subprocess.check_output(("git", *args), encoding="utf-8").strip()

def main():
    spine = git("rev-parse", "origin/research/v104-pocket-forecast-handoff")
    refs = git("for-each-ref", "--format=%(refname) %(objectname) %(symref)", "refs/remotes/origin")
    rows = []
    for line in refs.splitlines():
        ref, head, *symbolic = line.split()
        if symbolic:
            continue
        row = {"ref": ref, "head": head}
        left, right = map(int, git("rev-list", "--left-right", "--count", f"{spine}...{head}").split())
        row.update(spine_only=left, branch_only=right)
        if not right:
            row["disposition"] = "ancestral"
        else:
            equivalent = git("cherry", spine, head).splitlines()
            row["patch_equivalent"] = sum(line.startswith("-") for line in equivalent)
            row["unique_nonmerge"] = sum(line.startswith("+") for line in equivalent)
            row["unique_merges"] = right - len(equivalent)
            row["tree_equal"] = git("rev-parse", f"{head}^{{tree}}") == git("rev-parse", f"{spine}^{{tree}}")
            row["disposition"] = ("patch-equivalent" if not row["unique_nonmerge"] and not row["unique_merges"]
                                  else "archived-pending-review")
            row["unique_commits"] = git("log", "--right-only", "--cherry-pick", "--no-merges", "--format=%h %s", f"{spine}...{head}").splitlines()
            row["changed_paths"] = git("diff", "--name-status", f"{spine}...{head}").splitlines()
            base = git("merge-base", spine, head)
            row["merge_base"] = base
            branch_paths = set(git("diff", "--name-only", "--no-renames", base, head).splitlines())
            spine_paths = set(git("diff", "--name-only", "--no-renames", spine, head).splitlines())
            row["same_path_at_both_tips"] = sorted(branch_paths - spine_paths)
            row["different_path_at_tips"] = sorted(branch_paths & spine_paths)
        rows.append(row)
    Path("docs/unified-platform-branch-audit.json").write_text(
        json.dumps({"spine": spine, "branches": rows}, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline=chr(10)
    )
    print(Counter(row["disposition"] for row in rows))

if __name__ == "__main__":
    main()

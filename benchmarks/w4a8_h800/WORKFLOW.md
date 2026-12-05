# Version each subsequent optimization

This workflow applies to this H800 W4A8 grouped-GEMM investigation on the current Humming branch. The user requested local Git management for every optimization. It does not authorize a remote push or merge.

1. Start from the current branch and inspect `git status`. Record the exact parent commit, compiler/environment, fixture hash, fixed tile and explicit tuning. Preserve unrelated edits. Assign a unique experiment ID before editing.
2. State one hypothesis and the expected SASS/dependency change. Keep CTA 96x128x128, four stages, one CTA/SM, one complete-call kernel and one stream unless the user changes the scope. Record any diagnostic-only exception and do not promote it as compliant performance.
3. Keep the experiment reproducible: source change or a patch against its parent, full tuning, harness command, compiler hooks, CUBIN hash and artifact paths. Use a separate include tree/cache for rejected or diagnostic implementations. Never overwrite earlier result files.
4. Check correctness against original Humming on the complete output. Run fresh paired timing with the matched control; preserve block arrays and telemetry. Use separate NCU/SASS captures for diagnosis. For a promoted synchronization/lifetime change, also cover extra seeds, empty/boundary routes and the relevant sanitizers. State what was not checked.
5. Write a record using [EXPERIMENT_TEMPLATE.md](EXPERIMENT_TEMPLATE.md): what changed, what happened, what evidence supports the explanation, and whether it is retained, rejected, diagnostic, invalidated or incomplete. Failed experiments still need a version and a reason. Do not infer hardware causality merely from an aggregate utilization change.
6. Commit that attempt on the **current Humming branch** before beginning the next substantive optimization. An accepted change commits production code/config and evidence together. A rejected change commits its isolated patch/config/results and keeps the production path unchanged. If long-running validation is pending, commit the implementation and a clearly marked pending record, then add a follow-up validation commit; do not present it as accepted yet.
7. Use conventional commit messages, `git commit -s`, and the repository's required truthful tool/model co-author trailer. Stage explicit paths, inspect the staged diff, and run `git diff --check`. Record the resulting hash in the experiment index in the next record/update; never fabricate a self-referential commit hash.
8. Report the commit ID and disposition. Leave the branch locally committed; push only when explicitly requested. Do not rewrite prior experiment commits to hide failed attempts.

Large NCU/CUBIN/tensor/trace artifacts should stay outside Git with paths, byte sizes and hashes in a manifest. Keep the small source/config/metric/result evidence in Git. Historical scripts in this archive are frozen snapshots, not style templates for new production code.

## Retrospective versions

The first archive was created after the experiments. Its commits separate the existing bucket interface, IMAD mapping, K32 issue schedule, dispatch investigation, role/overlap investigation and stage-timing/output configuration. They accurately preserve available evidence but are not claimed to be commits made at each historical measurement. Future work must follow the per-attempt sequence above.

# Release verification
- Synthetic selftest: PASS. All three model families, reference trials, sign/risk decision, paired evaluation, exact-vector grouping, simulated interrupted checkpoint, corrupt artifact recovery, dependency checks, source readers, pack manifest.
- Report regeneration: five figures and five tables successfully generated from the locked manuscript's aggregate CSVs, with the five numerical table fragments matching the locked tables in the regression test. No previous results are shipped as new results.
- The full training and sampling experiment has not been executed in this environment: the two research dataset inputs are not supplied here. Re-run the complete protocol on the original data before reporting new measured values.
- The release pins the original research environment. The synthetic test used Python 3.12 with locally installed packages (not the pinned original build); bitwise equality across different software environments is not guaranteed.

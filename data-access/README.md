# NGSIM US Highway 101 data access

The external-data replay uses the Federal Highway Administration Next Generation Simulation vehicle trajectories for US Highway 101.

- Official dataset DOI: <https://doi.org/10.21949/1504477>
- Provider: U.S. Department of Transportation Intelligent Transportation Systems DataHub
- Expected rows for the analyzed extract: 4,802,933
- Expected SHA-256: `431b8760a3d0fb7ec08bfbd7db1b4b5bbad0a16f71a8c2e373f5f87f33e9ad1d`

The source trajectory file is not redistributed in this repository. Retrieve it from the official record, retain the provider's license and citation information, and verify the file hash before analysis.

The metadata and query fields used for the analyzed extract are recorded in `ngsim-us101-manifest.json`. The retrieval helper can be inspected with:

```powershell
uv run python scripts/download_ngsim_validation.py --help
```

If the provider changes the returned content, do not treat a mismatched hash as equivalent to the analyzed extract. Record the new retrieval date and evaluate whether the change affects eligibility counts or derived results.

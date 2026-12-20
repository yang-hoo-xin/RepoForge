# BenchmarkDotNet dual Markdown export

This public reproduction exercises [BenchmarkDotNet #2394](https://github.com/dotnet/BenchmarkDotNet/issues/2394). It uses `Job.Dry` and the in-process toolchain to record one benchmark measurement. The argument is the fresh artifacts directory supplied by RepoForge. BenchmarkDotNet writes the reports under its `results` subdirectory.

Copy `ExportProbe.cs` and `ExportProbe.csproj` into `.repoforge-t01` at the root of the staged BenchmarkDotNet repository. The project references the checkout's `src/BenchmarkDotNet/BenchmarkDotNet.csproj` and targets .NET 7. Configure `public_reproduction` in the existing C# repository profile as follows.

```json
{
  "kind": "dotnet_console",
  "operation": "BenchmarkDotNet dual Markdown export",
  "project_path": ".repoforge-t01/ExportProbe.csproj",
  "assembly_name": "ExportProbe",
  "arguments": ["{artifacts_dir}"],
  "measurement": "RecordOneMeasurement",
  "reports": [
    {"path": "results/ExportProbe-report-github.md", "format": "github_markdown"},
    {"path": "results/ExportProbe-report-atlassian.md", "format": "atlassian_markdown"}
  ]
}
```

The reproduction uses the profile's host-selected SDK and NuGet configuration. The existing test project and `test_command` govern the formal regression independently of the reproduction.

To run the opt-in acceptance test, point `REPOFORGE_T01_ACCEPTANCE_BUNDLE` at a local JSON file with `source_root`, `profile_path`, `evidence_root`, and `reference_patch` as absolute paths, plus `baseline_target_sha256` and `reference_target_sha256` for `src/BenchmarkDotNet/Configs/ImmutableConfigBuilder.cs`. Use an empty evidence directory and a copy of baseline `2c999b9a2396a2c8138fa6e5ec093c6f35326b6a`. On Windows a short path leaves room for the SDK's generated paths.

```text
python -m pytest -q tests/integration/test_t01_reproduction_product_entry.py
```

The test intercepts the local Ollama transport and uses the evaluation-side patch to control the edit response. The task receives the public operation and an editable source window. The real SDK runs both reproductions and the existing regression. The evidence directory retains the actual request bodies, dispatch proofs, and report references for both tool interfaces.

using System;
using System.Linq;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Columns;
using BenchmarkDotNet.Configs;
using BenchmarkDotNet.Exporters;
using BenchmarkDotNet.Jobs;
using BenchmarkDotNet.Loggers;
using BenchmarkDotNet.Running;
using BenchmarkDotNet.Toolchains.InProcess.NoEmit;

public class ExportProbe
{
    [Benchmark]
    public int RecordOneMeasurement() => Environment.CurrentManagedThreadId;

    public static int Main(string[] args)
    {
        var config = ManualConfig.CreateEmpty()
            .WithArtifactsPath(args[0])
            .AddColumnProvider(DefaultColumnProviders.Instance)
            .AddLogger(ConsoleLogger.Default)
            .AddExporter(MarkdownExporter.GitHub, MarkdownExporter.Atlassian)
            .AddJob(Job.Dry.WithToolchain(InProcessNoEmitToolchain.Instance));
        var summary = BenchmarkRunner.Run<ExportProbe>(config);
        var measured = summary.Reports.Count(report => report.Success && report.GetResultRuns().Any());
        Console.WriteLine($"T01 successful measured benchmarks={measured}");
        return measured == 1 ? 0 : 2;
    }
}

using System.Reflection;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace SimdPaddleOCR.Server.Tests;

public sealed class SystemTests(ServerFixture server)
{
    private readonly HttpClient _client = server.Client;

    private static string ServerDir => typeof(SystemTests).Assembly.GetCustomAttributes<AssemblyMetadataAttribute>()
        .Single(a => a.Key == "ServerProjectDir").Value!;

    [Fact]
    public async Task Health()
    {
        using HttpResponseMessage live = await _client.GetAsync("/health/live");
        Assert.Equal("ok", (string)(await live.Json())["status"]!);
        using HttpResponseMessage ready = await _client.GetAsync("/health/ready");
        Assert.Equal("ready", (string)(await ready.Json())["status"]!);
    }

    [Fact]
    public async Task System_DescribesTheServer()
    {
        using HttpResponseMessage r = await _client.GetAsync("/api/v1/system");
        JsonNode d = await r.Json();
        Assert.Matches(@"^\d+\.\d+\.\d+", (string)d["server"]!["version"]!);
        Assert.Matches(@"^\d+\.\d+\.\d+", (string)d["server"]!["libraryVersion"]!);
        Assert.True((bool)d["server"]!["ready"]!);
        Assert.StartsWith(".NET", (string)d["runtime"]!["framework"]!);
        Assert.True((int)d["hardware"]!["logicalCores"]! > 0);
        Assert.Equal("Cpu", (string)d["hardware"]!["backend"]!);
        Assert.NotEmpty(d["hardware"]!["instructionSets"]!.AsArray());
        Assert.True((long)d["memory"]!["workingSetBytes"]! > 0);
        Assert.Equal(20 * 1024 * 1024, (long)d["limits"]!["maxUploadBytes"]!);
        Assert.Equal(4, (int)d["limits"]!["maxConcurrency"]!);
        Assert.True((long)d["gate"]!["completed"]! >= 0);
    }

    [Fact]
    public async Task Models_ListsTheCatalog()
    {
        using HttpResponseMessage r = await _client.GetAsync("/api/v1/models");
        JsonNode d = await r.Json();
        JsonArray models = d["models"]!.AsArray();
        string[] ids = [.. models.Select(m => (string)m!["id"]!)];
        Assert.Equal(["tiny", "small", "medium", "orientation", "layout", "table", "seal", "unwarp"], ids[..8]);
        Assert.Contains("korean", ids);
        JsonNode tiny = models.Single(m => (string)m!["id"]! == "tiny")!;
        Assert.Equal("loaded", (string)tiny["status"]!);
        Assert.Equal("ocr", (string)tiny["kind"]!);
        Assert.True((long)tiny["sizeBytes"]! > 1_000_000);
        Assert.True((double)tiny["loadMs"]! > 0);

        JsonArray languages = d["languages"]!.AsArray();
        Assert.Equal("zh", (string)languages[0]!["code"]!);
        Assert.Contains(languages, l => (string)l!["code"]! == "korean" && (string)l["nativeName"]! == "한국어");
        Assert.Equal(["digits", "ascii"], d["characterPresets"]!.AsArray().Select(p => (string)p!));
        Assert.Equal("tiny", (string)d["defaults"]!["model"]!);
    }

    [Fact]
    public async Task LoadModel_IsIdempotent()
    {
        using HttpResponseMessage first = await _client.PostAsync("/api/v1/models/TINY/load", null);
        JsonNode d = await first.Json();
        Assert.Equal("tiny", (string)d["id"]!);
        Assert.Equal("loaded", (string)d["status"]!);
    }

    [Fact]
    public async Task Cors_ExposesTheUsefulHeaders()
    {
        using HttpRequestMessage preflight = new(HttpMethod.Options, "/api/v1/ocr");
        preflight.Headers.Add("Origin", "http://intranet.example");
        preflight.Headers.Add("Access-Control-Request-Method", "POST");
        preflight.Headers.Add("Access-Control-Request-Headers", "x-api-key");
        using HttpResponseMessage r = await _client.SendAsync(preflight);
        Assert.Equal("*", r.Headers.GetValues("Access-Control-Allow-Origin").Single());

        using HttpRequestMessage get = new(HttpMethod.Get, "/health/live");
        get.Headers.Add("Origin", "http://intranet.example");
        using HttpResponseMessage g = await _client.SendAsync(get);
        string exposed = g.Headers.GetValues("Access-Control-Expose-Headers").Single();
        Assert.Contains("Server-Timing", exposed);
        Assert.Contains("Retry-After", exposed);
    }

    /// <summary>
    /// The OpenAPI document is committed as web/openapi.json; the web app's types are generated from it.
    /// Run with UPDATE_OPENAPI=1 to accept a change.
    /// </summary>
    [Fact]
    public async Task OpenApi_MatchesTheSnapshot()
    {
        using HttpResponseMessage r = await _client.GetAsync("/openapi/v1.json");
        JsonObject doc = (await r.Json()).AsObject();
        doc.Remove("servers");
        string actual = doc.ToJsonString(new JsonSerializerOptions { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping })
            .ReplaceLineEndings("\n") + "\n";

        string path = Path.Combine(ServerDir, "web", "openapi.json");
        if (Environment.GetEnvironmentVariable("UPDATE_OPENAPI") == "1")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            await File.WriteAllTextAsync(path, actual, TestContext.Current.CancellationToken);
            return;
        }
        Assert.True(File.Exists(path), $"{path} is missing; run the tests with UPDATE_OPENAPI=1");
        string expected = (await File.ReadAllTextAsync(path, TestContext.Current.CancellationToken)).ReplaceLineEndings("\n");
        Assert.True(expected == actual, "The OpenAPI document changed. Review it, then run the tests with UPDATE_OPENAPI=1 and rebuild the web app.");
    }

    [Fact]
    public async Task OpenApi_DescribesEveryInferenceEndpoint()
    {
        using HttpResponseMessage r = await _client.GetAsync("/openapi/v1.json");
        JsonNode doc = await r.Json();
        foreach (string path in new[] { "ocr", "document", "layout", "table", "seal", "unwarp", "orientation", "detect", "classify", "recognize" })
        {
            JsonNode op = doc["paths"]![$"/api/v1/{path}"]!["post"]!;
            JsonObject content = op["requestBody"]!["content"]!.AsObject();
            Assert.Equal(["multipart/form-data", "image/*", "application/octet-stream"], content.Select(c => c.Key));
            Assert.Contains("file", content["multipart/form-data"]!["schema"]!["required"]!.AsArray().Select(f => (string)f!));
            foreach (string status in new[] { "200", "400", "413", "415", "422", "503" })
                Assert.True(op["responses"]!.AsObject().ContainsKey(status), $"{path}: no {status}");
        }
        JsonArray ocrParams = doc["paths"]!["/api/v1/ocr"]!["post"]!["parameters"]!.AsArray();
        Assert.Contains(ocrParams, p => (string)p!["name"]! == "characterPreset" && (string)p["in"]! == "query");
    }

    [Fact]
    public async Task WebApp_IsServedWithHistoryFallback()
    {
        if (!File.Exists(Path.Combine(ServerDir, "wwwroot", "index.html")))
            Assert.Skip("The web app is not built (wwwroot/index.html is missing).");

        foreach (string route in new[] { "/", "/ocr", "/system", "/history/123" })
        {
            using HttpResponseMessage r = await _client.GetAsync(route);
            Assert.Equal(200, (int)r.StatusCode);
            Assert.Equal("text/html", r.Content.Headers.ContentType?.MediaType);
            Assert.Contains("no-cache", r.Headers.CacheControl?.ToString());
            Assert.Contains("<div id=\"app\"", await r.Content.ReadAsStringAsync());
        }

        using HttpResponseMessage sample = await _client.GetAsync("/samples/sample.jpg");
        Assert.Equal("image/jpeg", sample.Content.Headers.ContentType?.MediaType);
    }
}

using System.Net.Http.Headers;
using System.Text.Json.Nodes;
using System.Threading.RateLimiting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using SimdPaddleOCR.Server.Hosting;

namespace SimdPaddleOCR.Server.Tests;

/// <summary>Servers with non-default settings: API key, small limits, invalid options, a failing service.</summary>
public sealed class HostVariantTests(ServerFixture server)
{
    [Fact]
    public async Task ApiKey_ProtectsApiOnly()
    {
        await using WebApplicationFactory<Program> host = server.With(("OCR:ApiKey", "s3cret"));
        using HttpClient client = host.CreateClient();

        using HttpResponseMessage none = await client.GetAsync("/api/v1/system");
        JsonNode missing = await none.Problem(401, "unauthorized");
        Assert.Contains("X-API-Key", (string)missing["detail"]!);
        Assert.Equal("Bearer", none.Headers.WwwAuthenticate.Single().Scheme);

        using HttpRequestMessage wrong = new(HttpMethod.Post, "/api/v1/ocr") { Content = Http.Form("sample.jpg") };
        wrong.Headers.Add("X-API-Key", "s3cre7");
        using HttpResponseMessage wrongResponse = await client.SendAsync(wrong);
        Assert.Contains("not valid", (string)(await wrongResponse.Problem(401, "unauthorized"))["detail"]!);

        using HttpRequestMessage header = new(HttpMethod.Get, "/api/v1/system");
        header.Headers.Add("X-API-Key", "s3cret");
        using HttpResponseMessage headerResponse = await client.SendAsync(header);
        Assert.True((bool)(await headerResponse.Json())["apiKeyRequired"]!);

        using HttpRequestMessage bearer = new(HttpMethod.Get, "/api/v1/models");
        bearer.Headers.Authorization = new AuthenticationHeaderValue("Bearer", "s3cret");
        using HttpResponseMessage bearerResponse = await client.SendAsync(bearer);
        Assert.Equal(200, (int)bearerResponse.StatusCode);

        // health checks, the API reference and the web app stay open
        foreach (string open in new[] { "/health/live", "/openapi/v1.json" })
        {
            using HttpResponseMessage r = await client.GetAsync(open);
            Assert.Equal(200, (int)r.StatusCode);
        }
    }

    [Fact]
    public async Task NoApiKey_ByDefault()
    {
        using HttpResponseMessage r = await server.Client.GetAsync("/api/v1/system");
        Assert.False((bool)(await r.Json())["apiKeyRequired"]!);
    }

    [Fact]
    public async Task UploadLimit_Is413()
    {
        await using WebApplicationFactory<Program> host = server.With(("OCR:MaxUploadBytes", "10000"));
        using HttpClient client = host.CreateClient();

        using HttpResponseMessage raw = await client.PostAsync("/api/v1/ocr", Http.Raw("sample.jpg"));
        JsonNode p = await raw.Problem(413, "payload_too_large");
        Assert.Contains("10,000", (string)p["detail"]!);

        using HttpResponseMessage form = await client.PostAsync("/api/v1/ocr", Http.Form("sample.jpg"));
        await form.Problem(413, "payload_too_large");

        // a raw body without Content-Length is cut off at the limit too
        StreamContent chunked = new(File.OpenRead(Http.Asset("sample.jpg")));
        chunked.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
        using HttpRequestMessage request = new(HttpMethod.Post, "/api/v1/ocr") { Content = chunked };
        request.Headers.TransferEncodingChunked = true;
        using HttpResponseMessage streamed = await client.SendAsync(request);
        await streamed.Problem(413, "payload_too_large");
    }

    [Fact]
    public async Task PixelLimit_Is422()
    {
        await using WebApplicationFactory<Program> host = server.With(("OCR:MaxImagePixels", "100000"));
        using HttpClient client = host.CreateClient();
        using HttpResponseMessage r = await client.PostAsync("/api/v1/ocr", Http.Form("sample.jpg"));
        JsonNode p = await r.Problem(422, "image_too_large");
        Assert.Contains("100,000", (string)p["detail"]!);
    }

    [Theory]
    [InlineData("OCR:DefaultModel", "huge", "DefaultModel")]
    [InlineData("OCR:DefaultLanguage", "klingon", "DefaultLanguage")]
    [InlineData("OCR:Preload", "tiny,gpt", "gpt")]
    [InlineData("OCR:MaxConcurrency", "0", "MaxConcurrency")]
    [InlineData("OCR:MaxQueue", "-1", "MaxQueue")]
    public async Task InvalidOptions_FailAtStartup(string key, string value, string mentioned)
    {
        await using WebApplicationFactory<Program> host = server.With((key, value));
        OptionsValidationException ex = Assert.Throws<OptionsValidationException>(() => host.CreateClient());
        Assert.Contains(mentioned, ex.Message);
    }

    [Fact]
    public async Task UnexpectedError_Is500WithoutDetails()
    {
        await using WebApplicationFactory<Program> host = server.Factory.WithWebHostBuilder(b => b.ConfigureTestServices(s =>
            s.AddSingleton<SystemInfo>(_ => throw new InvalidOperationException("secret connection string"))));
        using HttpClient client = host.CreateClient();
        using HttpResponseMessage r = await client.GetAsync("/api/v1/system");
        JsonNode p = await r.Problem(500, "internal_error");
        Assert.DoesNotContain("secret", p.ToJsonString());
    }
}

[CollectionDefinition(DisableParallelization = true)]
public sealed class Sequential;

/// <summary>The queue is full: 503 with Retry-After, deterministically, by holding the only slot.</summary>
[Collection(nameof(Sequential))]
public sealed class GateTests(ServerFixture server)
{
    [Fact]
    public async Task FullQueue_Is503_AndQueuedRequestsRunWhenASlotFrees()
    {
        await using WebApplicationFactory<Program> host = server.With(("OCR:MaxConcurrency", "1"), ("OCR:MaxQueue", "1"));
        using HttpClient client = host.CreateClient();
        InferenceGate gate = host.Services.GetRequiredService<InferenceGate>();
        CancellationToken ct = TestContext.Current.CancellationToken;

        RateLimitLease held = await gate.AcquireAsync(ct);
        Assert.True(held.IsAcquired);
        Task<HttpResponseMessage> queued = client.PostAsync("/api/v1/detect", Http.Form("sample.jpg"), ct);
        while (gate.Statistics().Queued == 0)
        {
            Assert.False(queued.IsCompleted, "the request should wait for the slot");
            await Task.Delay(5, ct);
        }

        using HttpResponseMessage rejected = await client.PostAsync("/api/v1/detect", Http.Form("sample.jpg"), ct);
        await rejected.Problem(503, "server_busy");
        int retryAfter = (int)rejected.Headers.RetryAfter!.Delta!.Value.TotalSeconds;
        Assert.InRange(retryAfter, 1, 120);

        held.Dispose();
        using HttpResponseMessage ran = await queued;
        Assert.Equal(200, (int)ran.StatusCode);

        var stats = gate.Statistics();
        Assert.Equal(1, stats.Rejected);
        Assert.Equal(1, stats.Completed);
        Assert.Equal(0, stats.Queued);
        Assert.Equal(0, stats.Active);
        Assert.True(stats.AverageMs > 0);

        using HttpResponseMessage system = await client.GetAsync("/api/v1/system", ct);
        JsonNode reported = (await system.Json())["gate"]!;
        Assert.Equal(1, (int)reported["rejected"]!);
        Assert.Equal(1, (int)reported["completed"]!);
    }
}

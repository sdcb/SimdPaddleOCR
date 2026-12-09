using System.Net.Http.Headers;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;

[assembly: AssemblyFixture(typeof(SimdPaddleOCR.Server.Tests.ServerFixture))]

namespace SimdPaddleOCR.Server.Tests;

/// <summary>One server for the whole test run, CPU backend, with the models the tests use loaded up front.</summary>
public sealed class ServerFixture : IAsyncLifetime
{
    public WebApplicationFactory<Program> Factory { get; } = new WebApplicationFactory<Program>()
        .WithWebHostBuilder(b => b.UseSetting("OCR:Backend", "Cpu").UseSetting("OCR:MaxQueue", "1000"));

    public HttpClient Client { get; private set; } = null!;

    public async ValueTask InitializeAsync()
    {
        Client = Factory.CreateClient();
        foreach (string id in new[] { "tiny", "medium", "orientation", "layout", "table", "seal", "unwarp", "korean" })
        {
            using HttpResponseMessage r = await Client.PostAsync($"/api/v1/models/{id}/load", null);
            r.EnsureSuccessStatusCode();
        }
    }

    /// <summary>A separate server with extra settings; models load lazily there, so it is cheap when no inference runs.</summary>
    public WebApplicationFactory<Program> With(params (string Key, string Value)[] settings) => Factory.WithWebHostBuilder(b =>
    {
        foreach (var (key, value) in settings) b.UseSetting(key, value);
    });

    public async ValueTask DisposeAsync()
    {
        Client.Dispose();
        await Factory.DisposeAsync();
    }
}

internal static class Http
{
    public static string Asset(string name) => Path.Combine(AppContext.BaseDirectory, "assets", name);

    public static MultipartFormDataContent Form(string asset, params (string Name, string Value)[] fields)
    {
        MultipartFormDataContent form = [];
        ByteArrayContent file = new(File.ReadAllBytes(Asset(asset)));
        file.Headers.ContentType = new MediaTypeHeaderValue(asset.EndsWith(".png") ? "image/png" : "image/jpeg");
        form.Add(file, "file", asset);
        foreach (var (name, value) in fields) form.Add(new StringContent(value), name);
        return form;
    }

    public static ByteArrayContent Raw(string asset, string contentType = "image/jpeg")
    {
        ByteArrayContent body = new(File.ReadAllBytes(Asset(asset)));
        body.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        return body;
    }

    public static async Task<JsonNode> Json(this HttpResponseMessage response, int expectedStatus = 200)
    {
        string body = await response.Content.ReadAsStringAsync();
        Assert.True((int)response.StatusCode == expectedStatus, $"Expected {expectedStatus}, got {(int)response.StatusCode}: {body}");
        return JsonNode.Parse(body)!;
    }

    public static async Task<JsonNode> PostJson(this HttpClient client, string url, HttpContent content, int expectedStatus = 200)
    {
        using HttpResponseMessage response = await client.PostAsync(url, content);
        return await response.Json(expectedStatus);
    }

    /// <summary>Asserts an RFC 9457 problem with the given status and code, and returns it.</summary>
    public static async Task<JsonNode> Problem(this HttpResponseMessage response, int status, string code)
    {
        Assert.Equal("application/problem+json", response.Content.Headers.ContentType?.MediaType);
        JsonNode p = await response.Json(status);
        Assert.Equal(status, (int)p["status"]!);
        Assert.Equal(code, (string)p["code"]!);
        Assert.False(string.IsNullOrEmpty((string?)p["title"]));
        Assert.Equal(response.Headers.GetValues("X-Request-Id").Single(), (string)p["traceId"]!);
        return p;
    }

    public static float[][] Points(JsonNode? polygon) =>
        [.. polygon!.AsArray().Select(p => new[] { (float)p![0]!, (float)p[1]! })];

    public static float[] Floats(JsonNode? array) => [.. array!.AsArray().Select(v => (float)v!)];

    /// <summary>bbox must be the bounds of polygon.</summary>
    public static void AssertBboxMatches(JsonNode item)
    {
        float[][] polygon = Points(item["polygon"]);
        float[] bbox = Floats(item["bbox"]);
        Assert.NotEmpty(polygon);
        Assert.Equal(polygon.Min(p => p[0]), bbox[0], 0.05f);
        Assert.Equal(polygon.Min(p => p[1]), bbox[1], 0.05f);
        Assert.Equal(polygon.Max(p => p[0]), bbox[2], 0.05f);
        Assert.Equal(polygon.Max(p => p[1]), bbox[3], 0.05f);
    }

    public static readonly JsonSerializerOptions Indented = new() { WriteIndented = true };
}

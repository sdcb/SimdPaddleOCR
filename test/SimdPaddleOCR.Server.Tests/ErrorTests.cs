using System.Net.Http.Headers;
using System.Text;
using System.Text.Json.Nodes;

namespace SimdPaddleOCR.Server.Tests;

/// <summary>Every rejected request is an RFC 9457 problem with a stable code, a field-level error where it applies, and the request id.</summary>
public sealed class ErrorTests(ServerFixture server)
{
    private readonly HttpClient _client = server.Client;

    private async Task<JsonNode> Rejects(string url, HttpContent content, int status, string code)
    {
        using HttpResponseMessage response = await _client.PostAsync(url, content);
        return await response.Problem(status, code);
    }

    private static string FieldError(JsonNode problem, string field)
    {
        JsonObject errors = problem["errors"]!.AsObject();
        Assert.True(errors.ContainsKey(field), $"no error for '{field}': {errors.ToJsonString()}");
        return (string)errors[field]![0]!;
    }

    [Theory]
    [InlineData("/api/v1/ocr", "model", "huge")]
    [InlineData("/api/v1/ocr", "language", "klingon")]
    [InlineData("/api/v1/ocr", "orientation", "yes")]
    [InlineData("/api/v1/ocr", "unwarp", "2")]
    [InlineData("/api/v1/ocr", "characters", "maybe")]
    [InlineData("/api/v1/ocr", "characterPreset", "hex")]
    [InlineData("/api/v1/ocr", "returnImage", "on")]
    [InlineData("/api/v1/document", "tables", "nope")]
    [InlineData("/api/v1/document", "seals", "")]
    [InlineData("/api/v1/unwarp", "format", "gif")]
    [InlineData("/api/v1/recognize", "language", "xx")]
    [InlineData("/api/v1/seal", "model", "large")]
    public async Task InvalidValue_IsAFieldError(string url, string field, string value)
    {
        if (value == "")
        {
            // an empty field counts as absent, so it is accepted
            using HttpResponseMessage ok = await _client.PostAsync(url, Http.Form("sample.jpg", (field, value)));
            Assert.Equal(200, (int)ok.StatusCode);
            return;
        }
        JsonNode p = await Rejects(url, Http.Form("sample.jpg", (field, value)), 400, "invalid_argument");
        Assert.NotEmpty(FieldError(p, field));
    }

    [Fact]
    public async Task InvalidQueryValue_IsAFieldErrorToo()
    {
        JsonNode p = await Rejects("/api/v1/ocr?model=huge", Http.Raw("sample.jpg"), 400, "invalid_argument");
        Assert.Contains("tiny", FieldError(p, "model"));
    }

    [Fact]
    public async Task UnknownField_ListsTheAllowedOnes()
    {
        JsonNode p = await Rejects("/api/v1/ocr", Http.Form("sample.jpg", ("modle", "tiny")), 400, "invalid_argument");
        string error = FieldError(p, "modle");
        Assert.Contains("model", error);
        Assert.Contains("characterPreset", error);

        JsonNode none = await Rejects("/api/v1/orientation?model=tiny", Http.Raw("sample.jpg"), 400, "invalid_argument");
        Assert.NotEmpty(FieldError(none, "model"));
    }

    [Fact]
    public async Task AllErrorsAreReportedAtOnce()
    {
        JsonNode p = await Rejects("/api/v1/ocr", Http.Form("sample.jpg", ("model", "x"), ("language", "y"), ("bogus", "z")), 400, "invalid_argument");
        Assert.Equal(3, p["errors"]!.AsObject().Count);
    }

    [Fact]
    public async Task RepeatedField_IsRejected()
    {
        JsonNode p = await Rejects("/api/v1/ocr?model=tiny", Http.Form("sample.jpg", ("model", "small")), 400, "invalid_argument");
        Assert.Contains("more than once", FieldError(p, "model"));
    }

    [Fact]
    public async Task PresetAndExplicitCharacters_CannotBeCombined()
    {
        JsonNode p = await Rejects("/api/v1/ocr", Http.Form("sample.jpg", ("characterPreset", "digits"), ("allowedCharacters", "abc")), 400, "invalid_argument");
        Assert.NotEmpty(p["errors"]!.AsObject());
    }

    [Fact]
    public async Task FileProblems()
    {
        MultipartFormDataContent noFile = [];
        noFile.Add(new StringContent("tiny"), "model");
        JsonNode missing = await Rejects("/api/v1/ocr", noFile, 400, "invalid_argument");
        Assert.NotEmpty(FieldError(missing, "file"));

        MultipartFormDataContent two = Http.Form("sample.jpg");
        two.Add(new ByteArrayContent(File.ReadAllBytes(Http.Asset("sample.jpg"))), "file", "again.jpg");
        Assert.NotEmpty(FieldError(await Rejects("/api/v1/ocr", two, 400, "invalid_argument"), "file"));

        MultipartFormDataContent wrongName = [];
        wrongName.Add(new ByteArrayContent(File.ReadAllBytes(Http.Asset("sample.jpg"))), "image", "sample.jpg");
        Assert.NotEmpty(FieldError(await Rejects("/api/v1/ocr", wrongName, 400, "invalid_argument"), "image"));

        MultipartFormDataContent empty = [];
        empty.Add(new ByteArrayContent([]), "file", "empty.jpg");
        Assert.NotEmpty(FieldError(await Rejects("/api/v1/ocr", empty, 400, "invalid_argument"), "file"));

        await Rejects("/api/v1/ocr", new ByteArrayContent([]) { Headers = { ContentType = new("image/png") } }, 400, "invalid_argument");
    }

    [Theory]
    [InlineData("text/plain")]
    [InlineData("application/json")]
    [InlineData("application/x-www-form-urlencoded")]
    public async Task WrongContentType_Is415(string contentType)
    {
        StringContent body = new("hello", Encoding.UTF8);
        body.Headers.ContentType = new MediaTypeHeaderValue(contentType);
        JsonNode p = await Rejects("/api/v1/ocr", body, 415, "unsupported_media_type");
        Assert.Contains("multipart/form-data", (string)p["detail"]!);
    }

    [Fact]
    public async Task NoBody_Is415()
    {
        await Rejects("/api/v1/ocr", new ByteArrayContent([]), 415, "unsupported_media_type");
    }

    [Fact]
    public async Task UndecodableImage_Is422()
    {
        ByteArrayContent junk = new(Encoding.ASCII.GetBytes(new string('x', 4096)));
        junk.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
        await Rejects("/api/v1/ocr", junk, 422, "image_decode_failed");

        // a PNG signature followed by garbage
        byte[] png = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, .. Encoding.ASCII.GetBytes(new string('y', 512))];
        ByteArrayContent broken = new(png);
        broken.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
        await Rejects("/api/v1/document", broken, 422, "image_decode_failed");
    }

    [Fact]
    public async Task UnknownApiPath_IsAProblem404_NotTheSpa()
    {
        using HttpResponseMessage get = await _client.GetAsync("/api/v1/nope");
        JsonNode p = await get.Problem(404, "not_found");
        Assert.Contains("/scalar", (string)p["detail"]!);

        using HttpResponseMessage old = await _client.PostAsync("/api/ocr", Http.Form("sample.jpg"));
        await old.Problem(404, "not_found");

        using HttpResponseMessage health = await _client.GetAsync("/health/nope");
        await health.Problem(404, "not_found");
    }

    [Fact]
    public async Task WrongMethod_IsAProblem()
    {
        using HttpResponseMessage get = await _client.GetAsync("/api/v1/ocr");
        JsonNode p = await get.Problem(405, "method_not_allowed");
        Assert.Contains("POST", (string)p["detail"]!);
        Assert.Equal(["POST"], get.Content.Headers.Allow);

        using HttpResponseMessage post = await _client.PostAsync("/api/v1/system", null);
        await post.Problem(405, "method_not_allowed");
        using HttpResponseMessage load = await _client.GetAsync("/api/v1/models/tiny/load");
        await load.Problem(405, "method_not_allowed");
    }

    [Fact]
    public async Task UnknownModelId_Is404()
    {
        using HttpResponseMessage r = await _client.PostAsync("/api/v1/models/gpt/load", null);
        JsonNode p = await r.Problem(404, "not_found");
        Assert.Contains("tiny", (string)p["detail"]!);
    }

    [Fact]
    public async Task RequestId_IsEchoedOrGenerated()
    {
        using HttpRequestMessage mine = new(HttpMethod.Post, "/api/v1/ocr?model=huge") { Content = Http.Raw("sample.jpg") };
        mine.Headers.Add("X-Request-Id", "client-123.a:b_c");
        using HttpResponseMessage echoed = await _client.SendAsync(mine);
        Assert.Equal("client-123.a:b_c", (string)(await echoed.Problem(400, "invalid_argument"))["traceId"]!);

        using HttpRequestMessage bad = new(HttpMethod.Get, "/health/live");
        bad.Headers.TryAddWithoutValidation("X-Request-Id", "has space<>");
        using HttpResponseMessage generated = await _client.SendAsync(bad);
        string id = generated.Headers.GetValues("X-Request-Id").Single();
        Assert.NotEqual("has space<>", id);
        Assert.NotEmpty(id);
    }
}

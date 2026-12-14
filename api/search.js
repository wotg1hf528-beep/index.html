export default async function handler(req, res) {
  res.setHeader("Cache-Control", "s-maxage=120, stale-while-revalidate=300");
  res.setHeader("X-Content-Type-Options", "nosniff");
  if (req.method !== "GET") return res.status(405).json({ error: "Method not allowed" });
  const q = String(req.query.q || "").trim().slice(0, 180);
  const type = req.query.type === "news" ? "news" : "web";
  if (q.length < 2) return res.status(400).json({ error: "اكتب عبارة بحث أطول." });
  try {
    if (type === "news") {
      const url = new URL("https://api.gdeltproject.org/api/v2/doc/doc");
      url.search = new URLSearchParams({ query: q, mode: "ArtList", format: "json", maxrecords: "10", sort: "DateDesc" });
      const response = await fetch(url, { headers: { "User-Agent": "NEXORA-AI/1.0" } });
      if (!response.ok) throw new Error("تعذر الاتصال بمصدر الأخبار.");
      const data = await response.json();
      const results = (data.articles || []).map(a => ({
        title: a.title || "خبر بدون عنوان",
        url: a.url,
        source: a.domain || a.sourceCountry || "مصدر خارجي",
        date: a.seendate || "",
        snippet: a.title || ""
      })).filter(x => x.url && /^https?:/.test(x.url));
      return res.status(200).json({ type, query: q, results, provider: "GDELT" });
    }
    const response = await fetch("https://html.duckduckgo.com/html/?" + new URLSearchParams({ q }), {
      headers: { "User-Agent": "Mozilla/5.0 (compatible; NEXORA-AI/1.0)" }
    });
    if (!response.ok) throw new Error("تعذر الاتصال بمحرك البحث.");
    const html = await response.text();
    const decode = s => s.replace(/&amp;/g, "&").replace(/&quot;/g, '"').replace(/&#x27;|&#39;/g, "'").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&nbsp;/g, " ").replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)));
    const results = [];
    const blocks = html.split(/class="result results_links[^"]*"/i).slice(1);
    for (const block of blocks) {
      if (results.length >= 10) break;
      const link = block.match(/<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i);
      if (!link) continue;
      let href = decode(link[1]);
      try {
        const parsed = new URL(href, "https://duckduckgo.com");
        const redirect = parsed.searchParams.get("uddg");
        if (redirect) href = redirect;
      } catch {}
      if (!/^https?:\/\//i.test(href)) continue;
      const snippetMatch = block.match(/class="result__snippet"[^>]*>([\s\S]*?)<\/a>|class="result__snippet"[^>]*>([\s\S]*?)<\/td>/i);
      const clean = s => decode(s.replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim());
      results.push({ title: clean(link[2]), url: href, snippet: clean(snippetMatch?.[1] || snippetMatch?.[2] || ""), source: new URL(href).hostname });
    }
    return res.status(200).json({ type, query: q, results, provider: "DuckDuckGo" });
  } catch (error) {
    return res.status(502).json({ error: error.message || "حدث خطأ أثناء البحث." });
  }
}
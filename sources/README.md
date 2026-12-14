# Threat-source registry

This directory stores provider metadata for NEXORA SECURITY. Entries are **catalogued providers, not live connections**.

## Current catalog
The registry currently records six established threat-intelligence services:
- Google Safe Browsing
- VirusTotal
- PhishTank
- OpenPhish
- URLhaus
- ThreatFox

Every provider must be checked for API availability, permitted use, update cadence, rate limits, attribution, privacy requirements, and false-positive handling before being marked connected.

## 150+ source target
The registry schema supports a large catalog, but do not add 150 names merely to inflate a counter. A provider may expose multiple feeds, and multiple feeds may share upstream data. Deduplicate upstream datasets and document provenance before counting a feed as independent.

## Required production architecture
1. Keep provider API keys on a server, never in browser JavaScript or the extension package.
2. Build server-side adapters with timeouts, caching, rate limiting, and provider-specific parsers.
3. Normalize results to a common indicator format: URL/domain/IP, verdict, confidence, first-seen, last-seen, source ID, and checked-at time.
4. Track each connector separately as connected, degraded, or disabled.
5. Combine independent evidence carefully; a missing result is not a clean bill of health.
6. Provide a false-positive review path and preserve source attribution.

URLhaus documents its community API and notes that commercial/for-profit use may require an enhanced subscription: https://urlhaus.abuse.ch/api/
The abuse.ch / Spamhaus API documentation describes the supported malware-intelligence datasets: https://abusech-docs.spamhaus.com/api-reference

"""Source & licence registry. Free access != right to resell: each source states its terms.
Values marked 'verify' MUST be legally reviewed before commercial launch."""

DEFAULT_SOURCES = [
    ("sec_edgar", "SEC EDGAR", "https://www.sec.gov/edgar", "US gov public domain; fair-access policy (10 req/s, declared User-Agent)", "yes", "yes",
     "Filings & XBRL companyfacts are public information. Must send descriptive User-Agent."),
    ("fred", "FRED (St. Louis Fed)", "https://fred.stlouisfed.org", "Per-series; some series carry third-party copyright", "verify", "restricted",
     "Check each series' copyright notice before redistributing."),
    ("eurostat", "Eurostat", "https://ec.europa.eu/eurostat", "CC BY 4.0 (reuse with attribution)", "yes", "yes", "Attribution required."),
    ("gleif", "GLEIF LEI data", "https://www.gleif.org", "CC0 1.0", "yes", "yes", "LEI and Level 2 parent relationships."),
    ("companies_house", "UK Companies House", "https://developer.company-information.service.gov.uk", "Open Government Licence v3", "yes", "yes", "API key required."),
    ("finra", "FINRA public data", "https://www.finra.org/finra-data", "FINRA terms of use", "verify", "restricted", "Short-interest data; check terms."),
    ("euronext", "Euronext", "https://www.euronext.com", "Proprietary; delayed data terms", "restricted", "no", "Do not redistribute without a licence."),
    ("stooq", "Stooq daily prices", "https://stooq.com", "Unclear / personal use", "verify", "no",
     "Prototype ONLY. Replace with a licensed price vendor before commercial launch."),
    ("manual", "Manual / curated entry", "-", "Internal", "yes", "yes", "Must still cite source_document."),
]


def register_default_sources(con):
    con.executemany(
        "INSERT OR IGNORE INTO source(source_id,name,url,license,commercial_use,redistribution,notes) VALUES (?,?,?,?,?,?,?)",
        DEFAULT_SOURCES,
    )
    con.commit()


def commercial_blockers(con):
    """Sources that are in use but not cleared for commercial redistribution."""
    return [dict(r) for r in con.execute(
        "SELECT source_id,commercial_use,redistribution FROM source WHERE commercial_use!='yes' OR redistribution!='yes'")]

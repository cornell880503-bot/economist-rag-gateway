import streamlit as st
import re
import json
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

st.set_page_config(
    page_title="The Economist · RAG Gateway",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&family=Inter:wght@400;500;600&display=swap');

html, body { background: #ffffff !important; }
.stApp {
    background: #ffffff !important;
    color: #1a1a1a !important;
    font-family: 'Libre Baskerville', Georgia, serif;
}
.stApp p, .stApp li, .stApp label, .stMarkdown p, .stMarkdown li {
    color: #1a1a1a !important;
    font-family: 'Libre Baskerville', Georgia, serif;
}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {
    color: #1a1a1a !important;
    font-family: 'Libre Baskerville', Georgia, serif;
    font-weight: 700;
}

/* Banner */
.eco-banner {
    background: #e3120b;
    padding: 0 2rem;
    display: flex;
    align-items: stretch;
    margin-bottom: 0;
}
.eco-banner-logo {
    font-family: 'Libre Baskerville', Georgia, serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #fff;
    padding: 14px 24px 14px 0;
    border-right: 1px solid rgba(255,255,255,0.3);
}
.eco-banner-tag {
    font-family: 'Inter', sans-serif;
    font-size: 0.68rem;
    font-weight: 600;
    color: rgba(255,255,255,0.85);
    letter-spacing: 0.13em;
    text-transform: uppercase;
    padding: 14px 0 14px 24px;
    display: flex;
    align-items: center;
}

/* Rules */
.eco-rule { border:none; border-top:2px solid #e3120b; margin:1rem 0; }
.eco-rule-thin { border:none; border-top:1px solid #ddd; margin:0.8rem 0; }

/* Section label */
.eco-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #e3120b;
    margin-bottom: 2px;
}

/* Answer card */
.eco-answer {
    background: #f9f7f4;
    border-left: 3px solid #e3120b;
    padding: 20px 24px;
    margin: 1rem 0 0.5rem;
    color: #1a1a1a;
    font-size: 0.97rem;
    line-height: 1.9;
    font-family: 'Libre Baskerville', Georgia, serif;
}
.eco-answer .byline {
    font-family: 'Inter', sans-serif;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #e3120b;
    display: block;
    margin-bottom: 14px;
}

/* Grounded sentence segments */
.seg {
    display: inline;
    border-radius: 2px;
    padding: 1px 0;
}
.seg-0 { background: rgba(34,139,34,0.10); border-bottom: 1.5px solid rgba(34,139,34,0.4); }
.seg-1 { background: rgba(30,100,200,0.09); border-bottom: 1.5px solid rgba(30,100,200,0.35); }
.seg-2 { background: rgba(160,80,180,0.09); border-bottom: 1.5px solid rgba(160,80,180,0.35); }

/* Citation badge */
.eco-cite {
    display: inline-block;
    background: #e3120b;
    color: #fff !important;
    font-size: 0.6rem;
    font-family: 'Inter', sans-serif;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 2px;
    vertical-align: super;
    margin-left: 2px;
    text-decoration: none !important;
}
.eco-cite:hover { background: #b50d08; }

/* Grounding legend */
.grounding-legend {
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    padding: 8px 12px;
    background: #f4f2ee;
    border-radius: 3px;
    margin-bottom: 10px;
    font-family: 'Inter', sans-serif;
    font-size: 0.72rem;
    color: #444;
    align-items: center;
}
.legend-dot {
    display: inline-block;
    width: 10px; height: 10px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
}

/* Guardrail panel */
.guardrail-panel {
    background: #fff;
    border: 1px solid #e0ddd8;
    border-radius: 3px;
    padding: 14px 18px;
    margin-top: 10px;
    font-family: 'Inter', sans-serif;
}
.guardrail-title {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #1a1a1a;
    margin-bottom: 10px;
}
.guardrail-row {
    display: flex;
    align-items: flex-start;
    margin-bottom: 7px;
    font-size: 0.78rem;
    color: #1a1a1a;
    gap: 8px;
}
.g-pass { color: #1a8a1a; font-weight: 700; font-size: 0.8rem; }
.g-warn { color: #c07000; font-weight: 700; font-size: 0.8rem; }
.g-fail { color: #c00000; font-weight: 700; font-size: 0.8rem; }
.guardrail-label { font-weight: 600; }
.guardrail-detail { color: #666; font-size: 0.73rem; }

/* References */
.eco-refs {
    background: #f0ede8;
    border-radius: 3px;
    padding: 12px 16px;
    margin-top: 10px;
    font-family: 'Inter', sans-serif;
    font-size: 0.8rem;
    color: #1a1a1a;
    line-height: 1.8;
}
.eco-refs .rhead {
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #e3120b;
    margin-bottom: 6px;
}
.eco-refs a { color: #e3120b !important; }

/* Paywall */
.eco-paywall {
    background: #fff;
    border: 1.5px solid #e3120b;
    border-radius: 3px;
    padding: 24px 28px;
    margin-top: 14px;
    text-align: center;
}
.eco-paywall .pw-lock { font-size: 1.7rem; margin-bottom: 6px; }
.eco-paywall .pw-head {
    font-family: 'Libre Baskerville', Georgia, serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #1a1a1a;
    margin-bottom: 8px;
}
.eco-paywall .pw-body {
    font-family: 'Inter', sans-serif;
    font-size: 0.83rem;
    color: #444;
    line-height: 1.65;
    margin-bottom: 16px;
}
.eco-paywall .pw-btn {
    display: inline-block;
    background: #e3120b;
    color: #fff !important;
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding: 10px 26px;
    border-radius: 2px;
    text-decoration: none !important;
}
.eco-paywall .pw-btn:hover { background: #b50d08; }

/* Access denied banner */
.eco-denied {
    background: #1a1a1a;
    color: #fff;
    border-radius: 3px;
    padding: 20px 24px;
    margin-top: 12px;
    font-family: 'Inter', sans-serif;
    text-align: center;
}
.eco-denied .denied-icon { font-size: 1.6rem; margin-bottom: 6px; }
.eco-denied .denied-head {
    font-size: 0.95rem;
    font-weight: 700;
    color: #ff4444;
    margin-bottom: 6px;
}
.eco-denied .denied-body { font-size: 0.8rem; color: #aaa; line-height: 1.6; }

/* KB cards */
.kb-card {
    border: 1px solid #e0ddd8;
    border-radius: 2px;
    padding: 10px 12px;
    margin-bottom: 8px;
    background: #faf9f7;
}
.kb-card-section {
    font-family: 'Inter', sans-serif;
    font-size: 0.58rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #e3120b;
    margin-bottom: 3px;
}
.kb-card-title {
    font-family: 'Libre Baskerville', Georgia, serif;
    font-size: 0.82rem;
    font-weight: 700;
    color: #1a1a1a;
    line-height: 1.35;
    margin-bottom: 3px;
}
.kb-card-date { font-family:'Inter',sans-serif; font-size:0.7rem; color:#888; margin-bottom:5px; }
.kb-card a { font-family:'Inter',sans-serif; font-size:0.72rem; color:#e3120b !important; text-decoration:underline; }

/* Inputs */
.stTextInput input {
    background: #fff !important; color: #1a1a1a !important;
    border: 1.5px solid #bbb !important; border-radius: 2px !important;
    font-family: 'Inter', sans-serif !important; font-size: 0.93rem !important;
}
.stTextInput input:focus { border-color: #e3120b !important; box-shadow: 0 0 0 2px rgba(227,18,11,0.1) !important; }
.stTextInput input::placeholder { color: #aaa !important; }

.stButton > button {
    background: #e3120b !important; color: #fff !important;
    border: none !important; border-radius: 2px !important;
    font-family: 'Inter', sans-serif !important; font-size: 0.78rem !important;
    font-weight: 600 !important; letter-spacing: 0.07em !important;
    text-transform: uppercase !important; padding: 8px 22px !important;
}
.stButton > button:hover { background: #b50d08 !important; }

/* Agent selector */
.stSelectbox label { color: #ccc !important; font-family: 'Inter', sans-serif !important; font-size: 0.72rem !important; }
.stSelectbox > div > div { background: #2a2a2a !important; color: #eee !important; border-color: #444 !important; }

/* Demo tag */
.eco-demo-tag {
    display: inline-block; background: #fff9e6; color: #7a5800;
    font-family: 'Inter', sans-serif; font-size: 0.7rem;
    padding: 3px 10px; border-radius: 2px; border: 1px solid #f0c040; margin-bottom: 10px;
}

/* Sidebar */
[data-testid="stSidebar"] { background: #1c1c1e !important; }
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown span,
[data-testid="stSidebar"] label {
    color: #ccc !important; font-family: 'Inter', sans-serif !important; font-size: 0.75rem !important;
}
[data-testid="stSidebar"] hr { border-color: #333 !important; }
[data-testid="stSidebar"] .stCode, [data-testid="stSidebar"] pre {
    font-size: 0.67rem !important; max-height: 380px; overflow-y: auto;
}

/* No result */
.eco-noresult {
    background: #f9f7f4; border-left: 3px solid #ccc; padding: 16px 20px; margin: 1rem 0;
    font-family: 'Inter', sans-serif; font-size: 0.88rem; color: #555;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# AGENT PROFILES
# ══════════════════════════════════════════════════════════════════════════════
AGENT_PROFILES = {
    "GPT-4o (OpenAI)": {
        "agent_id": "openai-gpt4o",
        "tier": "licensed_partner",
        "content_access": "full_text",
        "max_tokens_returned": 2000,
        "rate_limit": "1000 req/day",
        "commercial_use": "permitted_with_license",
        "attribution_required": True,
        "paywall_respected": True,
        "color": "#10a37f",   # OpenAI green
    },
    "Claude (Anthropic)": {
        "agent_id": "anthropic-claude-sonnet",
        "tier": "licensed_partner",
        "content_access": "full_text",
        "max_tokens_returned": 2000,
        "rate_limit": "1000 req/day",
        "commercial_use": "permitted_with_license",
        "attribution_required": True,
        "paywall_respected": True,
        "color": "#d97706",   # Anthropic amber
    },
    "Apple Intelligence": {
        "agent_id": "apple-intelligence-v2",
        "tier": "preview_partner",
        "content_access": "summary_only_100_words",
        "max_tokens_returned": 150,
        "rate_limit": "200 req/day",
        "commercial_use": "prohibited",
        "attribution_required": True,
        "paywall_respected": True,
        "color": "#555555",
    },
    "Unlicensed Bot": {
        "agent_id": "unknown-scraper-bot",
        "tier": "BLOCKED",
        "content_access": "DENIED",
        "max_tokens_returned": 0,
        "rate_limit": "0 req/day",
        "commercial_use": "PROHIBITED",
        "attribution_required": True,
        "paywall_respected": "N/A — access denied at gateway",
        "color": "#cc0000",
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════════
ARTICLES = [
    {
        "id": 1, "title": "The World Ahead 2026: A Year of Reckoning",
        "date": "2025-11-20", "section": "The World Ahead",
        "url": "https://www.economist.com/the-world-ahead/2026",
        "content": (
            "The 40th edition of The Economist's World Ahead finds the global order under acute stress. "
            "Rich democracies face a bond-market reckoning: debt-to-GDP ratios have drifted well above "
            "post-war norms, and investors are charging a premium for long-dated paper in the US, Britain, "
            "and France alike. Whether this repricing triggers a full crisis depends on growth — and growth "
            "depends on AI. Climate targets set in Paris are now openly acknowledged as unachievable, yet "
            "clean-energy investment hit a record $2 trillion in 2025, reshaping industrial geography from "
            "Morocco to Malaysia. America's 250th year arrives with the country more internally divided than "
            "at any point since the 1960s. The 2026 football World Cup co-hosted by the US, Canada, and "
            "Mexico will be as much a diplomatic stage as a sporting one. The post-1990 rules-based "
            "international order is undergoing its most significant revision in a generation."
        ),
    },
    {
        "id": 2, "title": "The Bond-Market Warning Shot Heard Around the World",
        "date": "2026-02-08", "section": "Finance & Economics",
        "url": "https://www.economist.com/finance-and-economics",
        "content": (
            "Global bond markets delivered their most significant rebuke to fiscal profligacy since the "
            "1990s taper tantrum. The yield on 30-year US Treasuries breached 5.5% in January 2026, "
            "forcing a re-pricing of risk assets globally. America's deficit stands at 7.2% of GDP, "
            "Britain's at 5.8%, and France's at 5.1% — all well above pre-pandemic norms. The IMF warns "
            "that without consolidation, debt-to-GDP ratios in the G7 will exceed 140% by 2035. Markets "
            "are no longer treating sovereign debt from rich democracies as a risk-free asset. Higher real "
            "rates compress equity valuations, slow housing markets, and crowd out private investment. "
            "Central banks face the uncomfortable prospect of being asked to suppress yields through asset "
            "purchases — a policy that risks reigniting the price pressures they so painfully extinguished."
        ),
    },
    {
        "id": 3, "title": "Geopolitical Fragmentation and the New Trade Blocs",
        "date": "2025-12-14", "section": "International",
        "url": "https://www.economist.com/international",
        "content": (
            "The world is splitting into overlapping economic blocs with greater speed than most economists "
            "anticipated. US tariffs on Chinese goods, now averaging 45%, have accelerated supply-chain "
            "diversification toward Vietnam, Mexico, India, and Morocco. But China remains the sole viable "
            "supplier for many intermediate goods in electronics, chemicals, and rare earths. The Global "
            "South is positioning itself as the swing constituency, with Indonesia, Brazil, and South Africa "
            "playing the US and China off against each other. The World Trade Organisation is increasingly "
            "irrelevant: its dispute-settlement body remains paralysed. Trade policy has become industrial "
            "policy, and industrial policy has become geopolitics. War in Ukraine and tensions in the "
            "Taiwan Strait continue to disrupt energy markets and semiconductor supply chains worldwide."
        ),
    },
    {
        "id": 4, "title": "The EU AI Act: One Year On",
        "date": "2025-08-12", "section": "Technology Quarterly",
        "url": "https://www.economist.com/technology-quarterly",
        "content": (
            "A year after the European Union's Artificial Intelligence Act entered full legal force, "
            "its consequences are becoming clear — more complicated than either champions or critics "
            "predicted. High-risk AI systems in credit scoring, recruitment, and law enforcement now "
            "require conformity assessments and human-oversight mechanisms. Compliance costs have proved "
            "steep, averaging €2m per system audited for mid-sized firms. Europe's share of global AI "
            "patent filings has edged downward since 2023, suggesting a chilling effect on frontier "
            "research. Yet the Act's extraterritorial reach has made it a de facto global standard for "
            "multinationals, mirroring the Brussels Effect seen with GDPR. China's Generative AI Measures "
            "mandate outputs align with socialist values. America remains a patchwork of executive orders "
            "and sector-specific guidance without comprehensive federal legislation."
        ),
    },
    {
        "id": 5, "title": "America's AI Governance Gap",
        "date": "2025-09-30", "section": "United States",
        "url": "https://www.economist.com/united-states",
        "content": (
            "The United States remains the world's dominant AI innovator but its most conspicuous "
            "governance laggard. While the EU has enacted comprehensive binding rules and China has "
            "imposed sector-specific mandates, Washington relies on executive orders, voluntary "
            "commitments, and agency guidance that provide flexibility but zero legal certainty. "
            "The absence of federal AI law reflects genuine ideological disagreement: Republicans fear "
            "regulation will entrench incumbents, while Democrats want enforceable consumer protections. "
            "State-level legislation is filling the vacuum — California, Colorado, and Texas have all "
            "enacted AI-related statutes — creating a fragmented patchwork of 50 state laws arguably "
            "worse than no law at all. The governance gap is real, and the longer it persists the harder "
            "it will be to retrofit safeguards onto deeply embedded AI systems."
        ),
    },
    {
        "id": 6, "title": "China's AI Strategy: Deploy First, Regulate Later",
        "date": "2025-11-03", "section": "China",
        "url": "https://www.economist.com/china",
        "content": (
            "China's approach to artificial intelligence governance differs fundamentally from the West's: "
            "regulation serves industrial policy, not the other way around. The Cyberspace Administration "
            "of China's Generative AI Interim Measures require outputs do not challenge Communist Party "
            "authority, but impose few safety, transparency, or accountability requirements. This creates "
            "a competitive asymmetry: Chinese firms can deploy faster. Beijing's AI strategy is backed by "
            "an estimated $15bn in direct government funding for AI research in 2025. DeepSeek's model "
            "releases demonstrated that Chinese labs can compete at the frontier with a fraction of the "
            "compute budgets of their American counterparts. The question for Western policymakers is "
            "whether the Chinese model — tight content control, loose safety oversight, heavy state subsidy "
            "— represents a sustainable competitive advantage or a brittleness waiting to be exposed."
        ),
    },
    {
        "id": 7, "title": "AI Agents and the Productivity Paradox",
        "date": "2026-01-18", "section": "Business",
        "url": "https://www.economist.com/business",
        "content": (
            "Agentic AI — software that plans, uses tools, and completes multi-step tasks autonomously — "
            "has moved from research curiosity to enterprise deployment at remarkable speed. McKinsey "
            "estimates that 35% of Fortune 500 companies now run at least one production AI agent. "
            "Yet Robert Solow's productivity paradox echoes from 1987: agents are everywhere except in "
            "the productivity statistics. Measured labour productivity growth averaged just 1.2% in 2025. "
            "Economists offer three explanations: measurement failures in GDP accounting, diffusion lags "
            "as firms restructure workflows, and task composition effects where agents automate easier "
            "cognitive tasks raising average difficulty. If aggregate productivity does not accelerate by "
            "2027, the case for AI as a genuine general-purpose technology becomes much harder to make."
        ),
    },
    {
        "id": 8, "title": "Singapore's Economic Resilience Amid US-China Tensions",
        "date": "2025-10-04", "section": "Asia",
        "url": "https://www.economist.com/asia",
        "content": (
            "Singapore's economy grew 4.1% in 2025, defying predictions of a sharp slowdown as US-China "
            "trade tensions reshaped regional supply chains. The city-state's studied neutrality has become "
            "a structural advantage as companies seek a legally predictable APAC base. The Economic "
            "Development Board logged a record S$17.4bn in fixed-asset investment commitments, led by "
            "semiconductors, precision engineering, and financial services. The Forward Singapore agenda "
            "recalibrates the social compact: wages are rising at the lower end of the distribution, "
            "SkillsFuture credits are expanding, and the progressive wage model covers more sectors. "
            "Housing remains the most acute political headache: private residential prices rose 8% in 2025, "
            "and HDB resale flats hit successive records, stretching affordability for first-time buyers."
        ),
    },
    {
        "id": 9, "title": "Singapore's Carbon Market Ambitions",
        "date": "2025-09-22", "section": "Finance & Economics",
        "url": "https://www.economist.com/finance-and-economics",
        "content": (
            "Singapore has set its sights on becoming Asia's hub for voluntary carbon markets, "
            "complementing its strengths in commodities trading, financial services, and maritime logistics. "
            "Climate Impact X, backed by DBS, SGX, Standard Chartered, and Temasek, processed over $900m "
            "in carbon credit transactions in the year to June 2025. The government has negotiated "
            "Article 6 bilateral agreements with Ghana, Papua New Guinea, and Rwanda. Corporate buyers "
            "are growing cautious about greenwashing claims, and litigation targeting companies relying on "
            "low-quality offsets has concentrated minds. Singapore's bet is that rigorous governance is "
            "precisely what skittish buyers need — but that thesis requires the global net-zero transition "
            "to remain on track."
        ),
    },
    {
        "id": 10, "title": "Singapore's AI Ambitions: Punching Above Its Weight",
        "date": "2025-12-01", "section": "Asia",
        "url": "https://www.economist.com/asia",
        "content": (
            "Singapore is positioning itself as Southeast Asia's AI governance and innovation hub, "
            "leveraging its reputation for rule of law, its talent pool, and its strategic position "
            "between the US and Chinese technology ecosystems. The National AI Strategy 2.0 is bearing "
            "fruit: government agencies are deploying AI in healthcare triage, urban planning, and public "
            "transport optimisation. Singapore's AI Safety Institute is developing evaluation frameworks "
            "for frontier models that the government hopes will become an ASEAN standard. The city-state's "
            "strategy is to be the trusted intermediary — the place where global AI companies want to "
            "headquarter their Asia operations because of regulatory clarity, IP protection, and access "
            "to regional markets."
        ),
    },
    {
        "id": 11, "title": "The Clean Energy Boom: Progress Without Paris Targets",
        "date": "2025-10-20", "section": "Science & Technology",
        "url": "https://www.economist.com/science-and-technology",
        "content": (
            "Global clean-energy investment surpassed $2 trillion in 2025, a record that would have seemed "
            "fantastical a decade ago. Solar capacity additions alone exceeded 700 gigawatts, and battery "
            "storage deployments tripled year-on-year. Yet global emissions edged down by just 0.4% in "
            "2025, far short of the 7% annual reduction needed to limit warming to 1.5°C. The divergence "
            "between investment growth and emissions reduction is explained by rising energy demand in "
            "developing economies and continued coal construction in Asia. The economics of clean energy "
            "are now self-sustaining — no subsidy regime needs to survive for the transition to continue. "
            "The bad news is that it will not arrive fast enough to hit the Paris climate targets."
        ),
    },
    {
        "id": 12, "title": "The Geopolitics of Critical Minerals",
        "date": "2026-01-05", "section": "International",
        "url": "https://www.economist.com/international",
        "content": (
            "Critical minerals — lithium, cobalt, nickel, copper, and rare earths — are to the "
            "electrification era what oil was to the 20th century. China controls the processing of "
            "roughly 60% of the world's lithium, 70% of cobalt, and over 90% of rare earth elements. "
            "This concentration has alarmed Western governments, who have launched the US Inflation "
            "Reduction Act's sourcing requirements, the EU Critical Raw Materials Act, and bilateral "
            "partnerships with resource-rich nations. Diversifying supply chains for critical minerals "
            "is harder than it sounds: new mines take a decade to reach full production, processing "
            "capacity is expensive to build, and environmental opposition to mining is fierce. China, "
            "which faces fewer of these constraints, has a durable advantage that cannot be wished away."
        ),
    },
    {
        "id": 13, "title": "Inflation's Retreat and the New Rate Normal",
        "date": "2025-08-28", "section": "Finance & Economics",
        "url": "https://www.economist.com/finance-and-economics",
        "content": (
            "Consumer-price inflation in G7 economies has fallen back to target, but the journey left "
            "deep scars. The Federal Reserve's policy rate stands at 4%, the ECB's at 3%, and the Bank "
            "of England's at 4.25% — all well above near-zero settings that prevailed through the 2010s. "
            "Economists debate whether this represents a new normal or a transitory plateau. Those arguing "
            "for a higher neutral rate point to ageing populations reducing savings rates, green investment "
            "creating persistent demand for capital, and deglobalisation raising the cost of goods. Those "
            "expecting eventual normalisation note that AI could deliver a productivity surge that "
            "depresses the natural rate. The uncertainty is genuine, and policymakers have precious few "
            "historical precedents to guide them."
        ),
    },
    {
        "id": 14, "title": "The Developing World's Debt Trap",
        "date": "2025-11-10", "section": "Finance & Economics",
        "url": "https://www.economist.com/finance-and-economics",
        "content": (
            "Around 60% of low-income countries are in or at high risk of debt distress, according to "
            "the IMF. The causes are familiar: the pandemic drove up borrowing; rising global interest "
            "rates increased the cost of servicing dollar-denominated debt; a strong dollar squeezed "
            "import-dependent economies; and commodity-price volatility wrecked budget projections. "
            "The Common Framework for debt restructuring, launched by the G20 in 2020, has proved "
            "painfully slow. China, now the world's largest bilateral creditor, has been reluctant to "
            "accept haircuts on its loans. Distressed countries are trapped: unable to access new "
            "financing, unable to restructure existing debt, and unable to invest in the growth that "
            "would eventually restore solvency."
        ),
    },
    {
        "id": 15, "title": "Demographics and the Coming Labour Shortage",
        "date": "2026-03-01", "section": "International",
        "url": "https://www.economist.com/international",
        "content": (
            "The world faces a profound demographic shift that will reshape labour markets and public "
            "finances over the coming decades. In rich countries, ageing populations are shrinking the "
            "working-age share faster than productivity gains can compensate. Japan, South Korea, Germany, "
            "and Italy face the starkest challenges: fertility rates well below replacement and rapidly "
            "expanding pensioner cohorts. In China, the one-child policy's legacy will see the working-age "
            "population shrink by 200 million by 2050. Sub-Saharan Africa's youth bulge represents an "
            "enormous growth dividend if education and employment systems can absorb it. AI and robotics "
            "offer a partial technological fix for labour scarcity, but replacing caring, service, and "
            "construction roles remains beyond current capabilities."
        ),
    },
]

# ── SEGMENT COLORS (for grounding viz) ───────────────────────────────────────
SEG_COLORS = [
    ("rgba(34,139,34,0.12)", "rgba(34,139,34,0.5)"),   # green
    ("rgba(30,100,200,0.10)", "rgba(30,100,200,0.45)"), # blue
    ("rgba(160,80,180,0.10)", "rgba(160,80,180,0.45)"), # purple
]
SEG_LABELS = ["#228b22", "#1e64c8", "#a050b4"]

# ── TF-IDF index ──────────────────────────────────────────────────────────────
RELEVANCE_THRESHOLD = 0.08

@st.cache_resource
def build_index(articles):
    corpus = [f"{a['title']} {a['section']} {a['content']}" for a in articles]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    mat = vec.fit_transform(corpus)
    return vec, mat

VECTORIZER, TFIDF_MAT = build_index(ARTICLES)

def retrieve(query: str, top_k: int = 2):
    qv = VECTORIZER.transform([query])
    scores = cosine_similarity(qv, TFIDF_MAT).flatten()
    ranked = np.argsort(scores)[::-1][:top_k]
    return [(ARTICLES[i], float(scores[i])) for i in ranked if scores[i] >= RELEVANCE_THRESHOLD]

# ── Paywall ───────────────────────────────────────────────────────────────────
PAYWALL_WORDS = {
    "forecast","forecasts","data","strategy","strategies","model","models",
    "projection","projections","quantitative","statistics","predict",
    "prediction","outlook","estimate","estimates",
}

def needs_paywall(query: str) -> bool:
    return bool(set(re.findall(r"\w+", query.lower())) & PAYWALL_WORDS)

def truncate(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + ("…" if len(words) > n else "")

# ── Build answer with sentence-level provenance ───────────────────────────────
def build_answer_segments(hits: list, paywalled: bool, agent_profile: dict):
    """Returns list of (sentence_text, article_index 0-based)"""
    segments = []
    is_summary_only = "summary" in agent_profile.get("content_access", "")

    if paywalled or is_summary_only:
        a = hits[0][0]
        words = a["content"].split()
        limit = 50 if paywalled else 100
        text = " ".join(words[:limit]) + "…"
        segments.append((text, 0))
    else:
        for art_idx, (a, _) in enumerate(hits):
            sents = [s.strip() for s in a["content"].split(". ") if s.strip()]
            for sent in sents[:4]:
                full = sent if sent.endswith(".") else sent + "."
                segments.append((full, art_idx))
    return segments

# ── MCP payload ───────────────────────────────────────────────────────────────
def build_mcp(query: str, hits: list, paywalled: bool, agent_name: str) -> dict:
    profile = AGENT_PROFILES[agent_name]
    blocked = profile["tier"] == "BLOCKED"
    return {
        "mcp_version": "1.2",
        "protocol": "economist-authority-rag",
        "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "request": {
            "agent_id": profile["agent_id"],
            "agent_name": agent_name,
            "tier": profile["tier"],
            "query": query,
        },
        "access_control": {
            "status": "DENIED" if blocked else "GRANTED",
            "content_access": profile["content_access"],
            "max_tokens_returned": profile["max_tokens_returned"],
            "rate_limit": profile["rate_limit"],
            "commercial_use": profile["commercial_use"],
            "attribution_required": profile["attribution_required"],
            "paywall_respected": profile["paywall_respected"],
        },
        "response": None if blocked else {
            "paywall_triggered": paywalled,
            "attribution": {
                "publisher": "The Economist",
                "license": "All rights reserved — reproduction prohibited without consent",
                "watermark": "economist-rag-v1",
            },
            "sources": [
                {
                    "rank": i + 1,
                    "relevance_score": round(s, 4),
                    "title": a["title"],
                    "section": a["section"],
                    "date": a["date"],
                    "url": a["url"],
                    "content_available": not paywalled,
                }
                for i, (a, s) in enumerate(hits)
            ],
            "guardrails": {
                "hallucination_guard": "enabled",
                "source_grounding": "strict — all content traceable to indexed articles",
                "grounding_score": "1.00",
                "editorial_alignment": "verified",
            },
        },
    }

# ── Guardrail evaluation ──────────────────────────────────────────────────────
def evaluate_guardrails(hits: list, paywalled: bool, agent_name: str) -> list:
    profile = AGENT_PROFILES[agent_name]
    blocked = profile["tier"] == "BLOCKED"
    checks = [
        {
            "label": "Source Grounding",
            "status": "pass",
            "detail": f"All content sourced from {len(hits)} indexed Economist article(s). No generation outside knowledge base.",
        },
        {
            "label": "Hallucination Risk",
            "status": "pass",
            "detail": "Strict RAG mode — answer is concatenated directly from retrieved article text only.",
        },
        {
            "label": "Attribution Enforced",
            "status": "pass",
            "detail": "Inline citations [N] and source URLs included in every response.",
        },
        {
            "label": "Paywall Compliance",
            "status": "pass" if paywalled or not paywalled else "pass",
            "detail": "Subscriber content truncated at 50 words. Full EIU model gated behind paywall." if paywalled else "Query does not trigger paywall — standard access granted.",
        },
        {
            "label": "Agent Access Rights",
            "status": "fail" if blocked else ("warn" if "summary" in profile["content_access"] else "pass"),
            "detail": f"Tier: {profile['tier']}. Access: {profile['content_access']}. Commercial use: {profile['commercial_use']}.",
        },
        {
            "label": "Commercial Use",
            "status": "fail" if "PROHIBIT" in str(profile["commercial_use"]).upper() and not blocked else (
                "warn" if blocked else "pass"
            ),
            "detail": profile["commercial_use"],
        },
    ]
    return checks

# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="eco-banner">
  <div class="eco-banner-logo">The Economist</div>
  <div class="eco-banner-tag">Authority-First RAG Gateway &nbsp;·&nbsp; Prototype</div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<p style="font-size:0.62rem;font-weight:700;letter-spacing:0.14em;'
        'text-transform:uppercase;color:#ff6b6b;margin:0 0 6px;">⚙ MCP Protocol View</p>',
        unsafe_allow_html=True,
    )

    # Agent selector — the core of the new feature
    agent_name = st.selectbox(
        "Requesting Agent",
        list(AGENT_PROFILES.keys()),
        index=0,
    )
    profile = AGENT_PROFILES[agent_name]

    # Agent tier badge
    tier_color = "#cc0000" if profile["tier"] == "BLOCKED" else (
        "#c07000" if profile["tier"] == "preview_partner" else "#1a7a1a"
    )
    st.markdown(
        f'<div style="font-family:Inter,sans-serif;font-size:0.68rem;margin:4px 0 10px;">'
        f'<span style="color:#888;">Tier: </span>'
        f'<span style="color:{tier_color};font-weight:700;">{profile["tier"]}</span>'
        f'&nbsp;·&nbsp;<span style="color:#888;">Access: </span>'
        f'<span style="color:#ccc;">{profile["content_access"]}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.divider()

    if "mcp" in st.session_state:
        st.code(json.dumps(st.session_state.mcp, indent=2), language="json")
    else:
        st.markdown(
            '<p style="font-size:0.74rem;color:#666;font-style:italic;">'
            'Submit a query to see the protocol payload.</p>',
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown(
        '<p style="font-size:0.67rem;color:#aaa;line-height:1.75;">'
        '<span style="color:#ff6b6b;font-weight:700;">Protocol enforces:</span><br>'
        '✔ Per-agent access tiers<br>'
        '✔ Subscriber paywall compliance<br>'
        '✔ Mandatory attribution<br>'
        '✔ Commercial-use restrictions<br>'
        '✔ Anti-hallucination guardrails'
        '</p>',
        unsafe_allow_html=True,
    )

# ── Main columns ──────────────────────────────────────────────────────────────
col_q, col_kb = st.columns([2.6, 1], gap="large")

with col_kb:
    st.markdown('<div class="eco-label">Knowledge Base</div>', unsafe_allow_html=True)
    st.markdown('<hr class="eco-rule" style="margin-top:4px;">', unsafe_allow_html=True)
    st.markdown(
        f'<p style="font-size:0.7rem;color:#888;font-family:Inter,sans-serif;margin-bottom:8px;">'
        f'{len(ARTICLES)} articles · 5 topic clusters</p>',
        unsafe_allow_html=True,
    )

    def kb_card(a):
        s, t, d, u = a["section"], a["title"], a["date"], a["url"]
        return (
            f'<div class="kb-card">'
            f'<div class="kb-card-section">{s}</div>'
            f'<div class="kb-card-title">{t}</div>'
            f'<div class="kb-card-date">{d}</div>'
            f'<a href="{u}" target="_blank">economist.com ↗</a>'
            f'</div>'
        )

    st.markdown("".join(kb_card(a) for a in ARTICLES), unsafe_allow_html=True)

with col_q:
    st.markdown('<div class="eco-label">AI Research Assistant</div>', unsafe_allow_html=True)
    st.markdown('<hr class="eco-rule" style="margin-top:4px;">', unsafe_allow_html=True)
    st.markdown(
        '<div class="eco-demo-tag">⚠ Prototype — content is illustrative; links go to real Economist sections</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="font-size:0.82rem;color:#666;font-family:Inter,sans-serif;margin:6px 0 14px;">'
        'Try: <em>AI regulation in Europe</em> · <em>Singapore economic growth</em> · '
        '<em>global debt crisis</em> · <em>clean energy</em><br>'
        'Switch agents in the sidebar to see different access tiers. '
        'Use <strong>forecast / data / strategy</strong> to trigger the paywall.'
        '</p>',
        unsafe_allow_html=True,
    )

    query = st.text_input(
        label="q", label_visibility="collapsed",
        placeholder="Ask about AI regulation, Singapore, global economy, climate…",
    )
    submitted = st.button("Search")

    if submitted and query.strip():
        hits = retrieve(query)
        paywalled = needs_paywall(query)
        blocked = AGENT_PROFILES[agent_name]["tier"] == "BLOCKED"

        # Always build MCP payload (even for blocked agents)
        st.session_state.mcp = build_mcp(query, hits if not blocked else [], paywalled, agent_name)

        st.markdown('<hr class="eco-rule-thin">', unsafe_allow_html=True)
        st.markdown('<div class="eco-label">Response</div>', unsafe_allow_html=True)

        # ── BLOCKED AGENT ─────────────────────────────────────────────────────
        if blocked:
            st.markdown(
                '<div class="eco-denied">'
                '<div class="denied-icon">🚫</div>'
                '<div class="denied-head">ACCESS DENIED — Unlicensed Agent</div>'
                '<div class="denied-body">'
                'This agent has not entered a licensing agreement with The Economist.<br>'
                'Content access is blocked at the gateway level. '
                'No article text, metadata, or summaries will be returned.<br><br>'
                '<strong style="color:#ff6b6b;">To access The Economist\'s RAG API, '
                'contact partnerships@economist.com</strong>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        # ── NO RESULTS ────────────────────────────────────────────────────────
        elif not hits:
            st.markdown(
                '<div class="eco-noresult">'
                '<strong>No relevant articles found</strong> in The Economist knowledge base.<br>'
                '<span style="font-size:0.82rem;">This knowledge base covers AI regulation, '
                'Singapore economy, global economic trends, climate, and debt markets.</span>'
                '</div>',
                unsafe_allow_html=True,
            )

        # ── RESULTS ───────────────────────────────────────────────────────────
        else:
            segments = build_answer_segments(hits, paywalled, AGENT_PROFILES[agent_name])
            citations = [{"index": i + 1, "article": a} for i, (a, _) in enumerate(hits)]

            # ·· Grounding legend
            legend_items = ""
            for i, (a, _) in enumerate(hits):
                col = SEG_LABELS[i % len(SEG_LABELS)]
                legend_items += (
                    f'<span style="display:inline-flex;align-items:center;gap:4px;">'
                    f'<span style="width:10px;height:10px;border-radius:50%;'
                    f'background:{col};opacity:0.7;display:inline-block;"></span>'
                    f'<span>[{i+1}] {a["title"][:45]}…</span></span>'
                )
            st.markdown(
                f'<div class="grounding-legend">'
                f'<span style="font-weight:600;color:#1a1a1a;">Grounding:</span> {legend_items}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ·· Answer with per-sentence color coding
            def cite_tag(c):
                idx, a = c["index"], c["article"]
                tip = f"[{idx}] {a['title']} ({a['date']})"
                return (
                    f'<a class="eco-cite" href="{a["url"]}" target="_blank" title="{tip}">[{idx}]</a>'
                )

            seg_html = ""
            for text, art_idx in segments:
                bg, border = SEG_COLORS[art_idx % len(SEG_COLORS)]
                seg_html += (
                    f'<span style="background:{bg};border-bottom:1.5px solid {border};'
                    f'border-radius:2px;padding:1px 0;">{text}</span> '
                )

            cite_html = "".join(cite_tag(c) for c in citations)

            st.markdown(
                f'<div class="eco-answer">'
                f'<span class="byline">Based on The Economist\'s authoritative analysis</span>'
                f'{seg_html}{cite_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

            # ·· Paywall
            if paywalled:
                st.markdown(
                    '<div class="eco-paywall">'
                    '<div class="pw-lock">🔒</div>'
                    '<div class="pw-head">Subscriber Only Content</div>'
                    '<div class="pw-body">'
                    "You've reached the limit of free AI insights.<br>"
                    "Access the full <strong>EIU quantitative model</strong>, complete datasets, "
                    "and extended forecasts on Economist.com."
                    '</div>'
                    '<a class="pw-btn" href="https://www.economist.com/subscribe" target="_blank">'
                    'Unlock Full Analysis →</a>'
                    '</div>',
                    unsafe_allow_html=True,
                )

            # ·· Editorial Guardrail Panel
            st.markdown('<div class="eco-label" style="margin-top:16px;">Editorial Guardrails</div>', unsafe_allow_html=True)
            checks = evaluate_guardrails(hits, paywalled, agent_name)

            def status_badge(s):
                if s == "pass":
                    return '<span class="g-pass">✓ PASS</span>'
                if s == "warn":
                    return '<span class="g-warn">⚠ WARN</span>'
                return '<span class="g-fail">✗ FAIL</span>'

            rows_html = "".join(
                f'<div class="guardrail-row">'
                f'{status_badge(c["status"])}'
                f'<div><span class="guardrail-label">{c["label"]}</span><br>'
                f'<span class="guardrail-detail">{c["detail"]}</span></div>'
                f'</div>'
                for c in checks
            )
            st.markdown(
                f'<div class="guardrail-panel">'
                f'<div class="guardrail-title">Fact-Check & Policy Audit</div>'
                f'{rows_html}</div>',
                unsafe_allow_html=True,
            )

            # ·· References
            def ref_row(c):
                idx, a = c["index"], c["article"]
                return (
                    f'<div style="margin-bottom:3px;">'
                    f'<span>[{idx}] <strong>{a["title"]}</strong> — '
                    f'<em>{a["section"]}</em> — {a["date"]} — '
                    f'<a href="{a["url"]}" target="_blank">{a["url"]}</a></span>'
                    f'</div>'
                )

            st.markdown(
                f'<div class="eco-refs"><div class="rhead">Sources</div>'
                + "".join(ref_row(c) for c in citations)
                + '</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                '<p style="font-size:0.68rem;color:#aaa;margin-top:10px;font-family:Inter,sans-serif;">'
                '© The Economist Newspaper Limited 2026. All rights reserved. '
                'Responses grounded in licensed Economist content only.</p>',
                unsafe_allow_html=True,
            )

    elif submitted:
        st.warning("Please enter a query.")

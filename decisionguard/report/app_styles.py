"""Custom CSS + small HTML builders for the Streamlit app chrome.

StatGuard ships with default Streamlit styling. DecisionGuard is the refined
sibling: it carries the report's own design identity up into the app shell, so
the tool and the report it produces read as one designed product.

Design language (2026 dashboard practice):
  - One type family (Inter) -- weight and size do the hierarchy work.
  - Perfect-Fourth type scale; tight heading leading, roomy body leading.
  - Stripe/Linear restraint: near-white surfaces, hairline borders, generous
    space; colour only on accents, data, and interactive states.
  - Cool slate neutrals (precision) + a single teal accent + amber for the
    "interpretation" boundary -- the one idea DecisionGuard sells.
  - Purposeful motion only: 200-320ms ease, used for feedback and entrance;
    fully disabled under prefers-reduced-motion.
  - Lucide-style inline SVG icons (no runtime dependency).
"""

# Lucide-style icons (stroke = currentColor, so they inherit text colour).
_IC_SHIELD = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
              'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
              '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
              '<path d="m9 12 2 2 4-4"/></svg>')
_IC_SPARK = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
             'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
             '<path d="M9.94 14.06A2 2 0 0 0 8.5 12.6L2.4 11l6.1-1.6A2 2 0 0 0 9.94 7.94L11.5 1.8 13.06 7.9a2 2 0 0 0 1.44 1.46L20.6 11l-6.1 1.6a2 2 0 0 0-1.44 1.46L11.5 20.2z"/></svg>')
_IC_CHART = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" '
             'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
             '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V6"/><path d="M8 17v-4"/></svg>')

ICON_SHIELD = _IC_SHIELD
ICON_SPARK = _IC_SPARK

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root{
  --ink:#19222e; --muted:#5a6776; --faint:#8b96a3;
  --line:#e8ebef; --line-soft:#eef1f4; --surface:#ffffff; --bg:#fafbfc;
  --teal:#0f6e6e; --teal-700:#0b5a5a; --teal-soft:#e7f1f1; --teal-line:#cfe6e6;
  --amber:#b45309; --amber-soft:#fff7ec; --amber-line:#f0e2cf;
}

/* one type family across the app */
.stApp, [data-testid="stSidebar"]{
  font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  -webkit-font-smoothing:antialiased; color:var(--ink);
}
.stApp{background:var(--bg);}
.block-container{max-width:1240px;padding-top:2.2rem;padding-bottom:3rem;}
[data-testid="stHeader"]{background:transparent;}

/* report panel + chat helpers */
.dg-panel-label{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:700;
  letter-spacing:.12em;text-transform:uppercase;color:var(--teal);margin:6px 0 12px;}
.dg-empty{border:1px dashed var(--line);border-radius:12px;background:var(--surface);
  padding:40px 24px;text-align:center;color:var(--faint);font-size:13.5px;}
.dg-think{font-size:13px;line-height:1.5;color:var(--muted);}
.dg-think b{color:var(--ink);font-weight:600;}
.dg-think .tool{color:var(--teal);font-weight:600;}

/* ---- hero ---- */
.dg-hero{animation:dg-rise .42s cubic-bezier(.2,.7,.2,1) both;}
.dg-eyebrow{display:inline-flex;align-items:center;gap:7px;color:var(--teal);
  font-size:11.5px;font-weight:700;letter-spacing:.16em;text-transform:uppercase;margin-bottom:12px;}
.dg-eyebrow svg{width:14px;height:14px;}
.dg-title{font-size:35px;line-height:1.1;font-weight:800;letter-spacing:-.022em;
  color:var(--ink);margin:0 0 12px;}
.dg-tagline{font-size:16px;line-height:1.6;color:var(--muted);max-width:610px;margin:0;}
.dg-tagline b{color:var(--ink);font-weight:600;}

/* ---- verified / interpretation legend ---- */
.dg-legend{display:flex;gap:10px;margin:20px 0 4px;flex-wrap:wrap;}
.dg-chip{display:inline-flex;align-items:center;gap:7px;font-size:12.5px;font-weight:600;
  padding:6px 12px;border-radius:999px;border:1px solid var(--line);
  transition:transform .18s ease, box-shadow .18s ease;}
.dg-chip svg{width:14px;height:14px;}
.dg-chip:hover{transform:translateY(-1px);box-shadow:0 4px 14px rgba(20,30,45,.07);}
.dg-chip.verified{background:var(--teal-soft);color:var(--teal);border-color:var(--teal-line);}
.dg-chip.interp{background:var(--amber-soft);color:var(--amber);border-color:var(--amber-line);}

/* ---- section label ---- */
.dg-section{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:700;
  letter-spacing:.12em;text-transform:uppercase;color:var(--teal);
  margin:30px 0 4px;padding-bottom:8px;border-bottom:1px solid var(--line);}

/* ---- sidebar brand ---- */
.dg-brand{display:flex;align-items:center;gap:10px;}
.dg-brand-mark{width:30px;height:30px;border-radius:8px;background:var(--teal);color:#fff;
  display:flex;align-items:center;justify-content:center;}
.dg-brand-mark svg{width:17px;height:17px;}
.dg-brand-name{font-size:19px;font-weight:800;letter-spacing:-.01em;color:var(--ink);line-height:1;}
.dg-brand-name .mark{color:var(--teal);}
.dg-brand-sub{font-size:11.5px;color:var(--muted);margin-top:3px;}

/* ---- how-it-works steps ---- */
.dg-steps{margin:2px 0 0;padding:0;list-style:none;}
.dg-steps li{display:flex;gap:10px;align-items:flex-start;margin:0 0 11px;
  font-size:12.5px;line-height:1.45;color:var(--muted);}
.dg-steps .n{flex:0 0 auto;width:19px;height:19px;border-radius:50%;background:var(--teal-soft);
  color:var(--teal);font-weight:700;font-size:11px;display:flex;align-items:center;justify-content:center;margin-top:1px;}
.dg-steps b{color:var(--ink);font-weight:600;}

/* ---- widgets: hairline borders, teal focus, soft motion ---- */
.stButton>button,.stDownloadButton>button{border-radius:9px;font-weight:600;
  transition:transform .16s ease, box-shadow .18s ease, background .16s ease;}
.stButton>button[kind="primary"]{background:var(--teal);border-color:var(--teal);}
.stButton>button[kind="primary"]:hover:not(:disabled){background:var(--teal-700);
  transform:translateY(-1px);box-shadow:0 6px 18px rgba(15,110,110,.22);}
.stDownloadButton>button:hover{transform:translateY(-1px);box-shadow:0 4px 14px rgba(20,30,45,.08);}
[data-testid="stTextArea"] textarea,[data-baseweb="textarea"]{border-radius:10px;transition:border-color .16s ease, box-shadow .16s ease;}
[data-testid="stTextArea"] textarea:focus{border-color:var(--teal)!important;
  box-shadow:0 0 0 3px rgba(15,110,110,.12)!important;}
[data-testid="stMetricValue"]{font-size:23px;font-weight:700;letter-spacing:-.01em;}
[data-testid="stMetricLabel"]{color:var(--muted);}
[data-testid="stFileUploaderDropzone"]{border-radius:11px;transition:border-color .16s ease,background .16s ease;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--teal-line);background:var(--teal-soft);}
hr,[data-testid="stSidebar"] hr{border-color:var(--line-soft);}

@keyframes dg-rise{from{opacity:0;transform:translateY(9px);}to{opacity:1;transform:none;}}
@media (prefers-reduced-motion: reduce){
  .dg-hero{animation:none;}
  .dg-chip,.stButton>button,.stDownloadButton>button,
  [data-testid="stTextArea"] textarea,[data-testid="stFileUploaderDropzone"]{transition:none;}
  .dg-chip:hover,.stButton>button:hover,.stDownloadButton>button:hover{transform:none;box-shadow:none;}
}
</style>
"""

HERO = f"""
<div class="dg-hero">
  <div class="dg-eyebrow">{_IC_SHIELD}DecisionGuard &middot; Verified Analysis</div>
  <div class="dg-title">Ask your data a question</div>
  <p class="dg-tagline">Upload a dataset and ask a business question. You get a report where
  the <b>verified findings</b> are kept separate from <b>AI interpretation</b>, and every
  number is traced to the statistical test that produced it.</p>
  <div class="dg-legend">
    <span class="dg-chip verified">{_IC_SHIELD}Verified &middot; computed &amp; traceable</span>
    <span class="dg-chip interp">{_IC_SPARK}Interpretation &middot; AI-generated</span>
  </div>
</div>
"""

BRAND = f"""
<div class="dg-brand">
  <div class="dg-brand-mark">{_IC_CHART}</div>
  <div>
    <div class="dg-brand-name">Decision<span class="mark">Guard</span></div>
    <div class="dg-brand-sub">Verified, auditable analysis</div>
  </div>
</div>
"""

HOW_IT_WORKS = """
<ul class="dg-steps">
  <li><span class="n">1</span><span>A statistical engine computes the numbers \u2014 <b>deterministic and reproducible</b>.</span></li>
  <li><span class="n">2</span><span>A model writes the narrative <b>only</b> from those verified results.</span></li>
  <li><span class="n">3</span><span>Anything it can't ground is <b>dropped, not guessed</b>.</span></li>
</ul>
"""

SECTION_QUESTION = '<div class="dg-section">Your question</div>'
